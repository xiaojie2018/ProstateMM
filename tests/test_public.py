"""Offline regression tests using only public parameters, aggregate counts and artificial inputs."""

import unittest
from pathlib import Path
import tempfile
import sys
import numpy as np
import torch
from scipy.special import softmax

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import spatial
import tcga
import tiles
import report
import calibration
from analysis import arrays, WEIGHTS, grade_fusion, obj, d_external
from plots import attention
from check_results import public, ssgsea


class StudyTests(unittest.TestCase):
    def test_release(self):
        report.integrity()
        public()
        with tempfile.TemporaryDirectory() as tmp:
            report.summaries(Path(tmp))

    def test_fusion_order(self):
        a = np.array([[[0.4, 0.1, 0.2, 0.3]], [[0.14, 0.55, 0.13, 0.18]]])
        clinical = np.array([[0.1, 0.6, 0.1, 0.2]])
        prior = np.array([0.2, 0.3, 0.2, 0.3])
        products = a * clinical / prior
        p = grade_fusion(a, clinical, prior)
        np.testing.assert_allclose(p, (products / products.sum(-1, keepdims=True)).mean(0))
        self.assertGreater(abs(p - softmax(np.log(products.mean(0)), axis=1)).max(), 0.01)

    def test_models(self):
        torch.set_num_threads(1)
        x = np.random.default_rng(23).standard_normal((48, 768)).astype("float32")
        xy = np.array([[i % 6, i // 6] for i in range(48)])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "tiles").mkdir()
            np.savez(folder / "tiles" / "demo.npz", features=x, coords=xy)
            row = dict(age=60, gg=1, pT="T2c", pN=None, arne=[8500, -2300], slides=["demo"])
            for task, shape in [("bcr", (3, 1)), ("grade", (3, 1, 4))]:
                p = spatial.predict(task, folder, [row])
                self.assertEqual(p.shape, shape)
                self.assertTrue(np.all((p > 0) & (p < 1)))
                if task == "grade":
                    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
                nets = [spatial.load_model(task, s)[0] for s in spatial.SEEDS]
                a = attention(x, xy, nets)
                groups = spatial.cells_for(spatial.normalized_xy(xy))
                for key in np.unique(groups):
                    self.assertLess(abs(a[groups == key].mean()), 0.001)
            model, transform = spatial.load_model("bcr", 2026)
            batch = [
                spatial.batch_input(dict(row, slides=["demo"] * n), transform, folder, "cpu")
                for n in (1, 2)
            ]
            with torch.no_grad():
                torch.testing.assert_close(
                    spatial.packed(model, batch),
                    torch.stack([model(*v)["bcr"] for v in batch]),
                    atol=1e-5,
                    rtol=1e-6,
                )
        probe = arrays(WEIGHTS / "bcr/tissue_probe.npz")
        n, m, h = tiles.pool(x, xy, probe)
        self.assertEqual(n.sum(), 48)
        np.testing.assert_allclose(m.sum(), tiles.probability(x, probe).sum())
        np.testing.assert_allclose((n @ h[:, 0]) / 48, x.astype(float).mean(0), atol=1e-6)

    def test_xml(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.xml"
            path.write_text(
                """<doc xmlns="test"><patient><bcr_patient_barcode>demo</bcr_patient_barcode>
            <stage_event><gleason_grading><primary_pattern>4</primary_pattern>
            <secondary_pattern>3</secondary_pattern><gleason_score>7</gleason_score></gleason_grading></stage_event>
            <biochemical_recurrence>NO</biochemical_recurrence>
            <age_at_initial_pathologic_diagnosis>60</age_at_initial_pathologic_diagnosis>
            <follow_ups><visit><days_to_first_biochemical_recurrence>400</days_to_first_biochemical_recurrence>
            <days_to_last_followup>900</days_to_last_followup></visit></follow_ups>
            <clinical_cqcf><psa_result_preop cde="1806">5</psa_result_preop><days_to_preop_psa cde="3335436">2</days_to_preop_psa></clinical_cqcf>
            <biospecimen_cqcf><method_of_sample_procurement cde="3103514">Open Radical Prostatectomy</method_of_sample_procurement>
            <days_to_sample_procurement cde="3288495">2</days_to_sample_procurement></biospecimen_cqcf>
            </patient></doc>"""
            )
            spec = dict(clinical_xml=path, patient_id="demo", cqcf_xml=[path])
            r = tcga.clinical(spec)
            self.assertEqual((r["bcr"], r["gg"], r["timing"], r["psa"]), (0, 2, [0, 0, 0], None))
            path.write_text(
                path.read_text()
                .replace(">NO<", ">YES<")
                .replace('cde="3335436">2', 'cde="3335436">1')
            )
            r = tcga.clinical(spec)
            self.assertEqual((r["timing"], r["psa"]), ([400, 1, 1], 5))

    def test_expression(self):
        import io

        genes = tcga.GENES
        content = "gene_id\tgene_name\tgene_type\ttpm_unstranded\n"
        for i, g in enumerate(genes + ["KLK3", "extra"]):
            content += f"ENSG{i}\t{g}\tprotein_coding\t{i+1}\n"
        x = tcga.expression(io.StringIO(content))
        self.assertAlmostEqual(x["KLK3"], np.log2(23))
        s = ssgsea(x.to_numpy()[None, :], list(x.index))
        self.assertEqual(s.shape, (1, 2))
        self.assertTrue(np.isfinite(s).all())

    def test_calibration(self):
        params = calibration.derive()
        self.assertAlmostEqual(params["offset"], -0.3707526264296266)
        np.testing.assert_allclose(
            calibration.apply(np.array([0.15, 0.65])), [0, 0.2792473735703734]
        )
        r = [
            dict(patient_id=str(i), gg=i % 4, bcr=y)
            for i, y in enumerate([0] * 236 + [1] * 33 + [-1] * 47)
        ]
        split = calibration.split(r)
        self.assertEqual(len(split), 106)
        self.assertEqual(sum(r[i]["bcr"] == 1 for i in split), 11)
        self.assertEqual(sum(r[i]["bcr"] >= 0 for i in split), 90)

    def test_external_fit_is_frozen(self):
        m = obj(WEIGHTS / "bcr" / "D.json")
        site = dict(x=np.arange(100).reshape(5, 20), raw_clinical=np.tile([63, 1, 0, 0, 0], (5, 1)))
        p = d_external(m, site)
        self.assertEqual(p.shape, (5,))
        site["y"] = np.array([0, 0, 0, 1, -1])
        np.testing.assert_array_equal(d_external(m, site), p)
        self.assertGreater(
            np.max(abs(d_external(m, {k: v[:4] for k, v in site.items()}) - p[:4])), 1e-4
        )
