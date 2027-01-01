# Optional cross-check. Use R 4.3.3 and Bioconductor GSVA 1.50.0.
# Rscript src/ssgsea.R <private/background.tsv> <private/scores.tsv>
suppressPackageStartupMessages(library(GSVA))
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2, !file.exists(args[2]))
panel <- read.csv("data/tableS1.csv",fileEncoding="UTF-8-BOM")
sets <- split(panel$matrix_symbol,panel$signature)
x <- as.matrix(read.delim(args[1],row.names=1,check.names=FALSE))
stopifnot(nrow(x)==19939, ncol(x)==337,all(is.finite(x)),all(unlist(sets) %in% rownames(x)))
result <- gsva(ssgseaParam(x,sets,alpha=0.25,normalize=FALSE,minSize=10,maxSize=10),verbose=FALSE)
write.table(t(result[c("AR","NE"),]),args[2],sep="\t",quote=FALSE,col.names=NA)
