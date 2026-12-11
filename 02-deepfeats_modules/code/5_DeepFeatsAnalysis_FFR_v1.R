## This code uses the DeepFeats output files and defines centroids,plots module data as heatmap
# and tallies module data by mouse

rm(list=ls())

setwd("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25")
## Load DeepFeats output files and look at the head of the data (head()) and dimensions (dim())

load('~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/FFR_correctedFilesAndOddMouseRemoved_121125_centroids.Rdata')
load('~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/FFR_correctedFilesAndOddMouseRemoved_121125_cluster_data_ratioTest.Rdata')
load('~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/FFR_correctedFilesAndOddMouseRemoved_121125_meta_data.Rdata')
load('~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/FFR_correctedFilesAndOddMouseRemoved_121125_phenovectors.Rdata')
load('~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/FFR_correctedFilesAndOddMouseRemoved_121125_ratioData.Rdata')
load('~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/FFR_correctedFilesAndOddMouseRemoved_121125_temporal_data.Rdata')

head(cluster_data)
dim(cluster_data[cluster_data$partition=="train",])
dim(cluster_data[cluster_data$partition=="test",])

head(ratioData)

head(meta_data)

head(phenovectors)

head(temporal_data)

dim(cluster_data)

dim(ratioData)

dim(meta_data)

dim(phenovectors)

dim(temporal_data)


## PLOT DENDROGRAM OF TRAINING CLUSTERS
## Do not merge data because it changes the row ordering which will give different clustering results compared to the app
library(clusterRepro)
library(dynamicTreeCut)
library(caret)
library(dendextend)
library(viridis)

## Define training and test datasets
trainIndices = cluster_data$partition == "train"
traind = phenovectors[trainIndices,]
testd = phenovectors[!trainIndices,]
head(traind)
head(testd)
dim(traind)
dim(testd)

## Find training data clusters
dmTrain <- dist(as.matrix(traind), method="euclidean") # distance matrix
fitTrain  = hclust(dmTrain, method="ward.D2") #"ward.D2" 
groupsTrain  <- cutreeDynamic(fitTrain, minClusterSize=10, distM=as.matrix(dmTrain), method="hybrid", deepSplit=4) # same settings as in DeepFeats app
(table(groupsTrain))
trainTab <- (table(groupsTrain))

## Build Dendrogram
dend <- as.dendrogram(fitTrain)
clusters <- groupsTrain[order.dendrogram(dend)]
clusters_numbers <- unique(clusters) - (0 %in% clusters)
n_clusters <- length(clusters_numbers)
cols <- magma(n_clusters)
rcols <- sample(cols)
n_clusters

## Plot
dend2 <- branches_attr_by_clusters(dend, as.numeric(clusters), values = rcols)
dend2 <- dend2 %>% set("labels", "") # no labels
plot(dend2, main = paste("TrainingDataClusters\n", n_clusters, "clusters", sep=" ")) # this might take some time to be generated
## Add colord bars and save the dendrogram image## Save the dendrogram image
ord_cols <- rcols[order(clusters_numbers)]  #magma(n_clusters)[order(clusters_numbers)]
tmp_cols  <- rep(1, length(clusters))
tmp_cols[clusters != 0] <- ord_cols[clusters != 0][clusters]
colored_bars(tmp_cols, y_shift = -2, rowLabels = "", y_scale=15)

pdf(file="TrainingClustersDendrogram_72clusters_colNorm.pdf")
plot(dend2, main = paste("TrainingDataClusters\n", n_clusters, "clusters", sep=" ") )
colored_bars(tmp_cols, y_shift = -2, rowLabels = "", y_scale=15)
dev.off()

## Define Training datasets
trainIndices = cluster_data$partition == "train"
traind = phenovectors[trainIndices,]
train_clusters = cluster_data$cluster[trainIndices]

## Compute Centroids
clusters = unique(train_clusters)
centroids = matrix(NA, nrow = length(clusters), ncol = ncol(phenovectors))
for(i in 1:length(clusters))
{
  cluster_sequences = traind[train_clusters == clusters[i],]
  centroids[i,] = colMeans(cluster_sequences)
}
rownames(centroids) = clusters
colnames(centroids) = colnames(phenovectors)

centroids = centroids[order(clusters),]
head(centroids)
dim(centroids)

## Define centroids for significant modules
ratioData = data.frame(ratioData)
mods= ratioData[ratioData$qvalues < 0.1,]
sigCent = centroids[rownames(mods), ]
head(sigCent)
dim(sigCent)

## SAVE RESULTS
#save(centroids, file="AllCentroids_FFR_colNorm.Rdata")
save(sigCent, file="sigModuleCentroids_FFR_colNorm.Rdata")

## PLOT HEATMAP AND PERFORM GROUPING OF CENTROIDS FOR FUNCTIONALLY SIMILAR MODULES
##use column scaling
## the grouping (cutree-rows) is tuned by eye and can be tested for biological effects below
## save file
library(pheatmap)
library(RColorBrewer)
library(viridis)


head(sigCent)

# adjust number of shades for the color palette and number of breaks for the heatmap to make use of the entire color palette and avoid outliders to skew the heatmap
head(sigCent)

#col.pal <- RColorBrewer::brewer.pal(11, "Spectral")
col.pal <- viridis(8)

pheatmap(sigCent, cex=0.8, scale="row", cluster_rows=T, cluster_cols=T, col=col.pal, main="barcoded centroids for significant clusters_colnorm 39 modules", cutree_rows=1)

data= cbind(cluster_data, meta_data)
head(data)
## Create Mouse ID
MouseID = paste(meta_data$Mouse, meta_data$State, meta_data$Sex, meta_data$Phase, sep="_")
head(MouseID)
data$MouseID <-MouseID
## Select Modular and NonModular data
allSig = data[data$modular ==T, ]
allnSig = data[data$modular ==F, ]
head(allSig)
head(allnSig)
## Tally Module Expression Per MouseID
mouseTallySig = table(allSig$MouseID, allSig$cluster)
mouseTallySig
dim(mouseTallySig)
sumSig = rowSums(mouseTallySig)
sumSig
mice.Sig <- data.frame(mouseTallySig)
head(mice.Sig)
tail(mice.Sig)
## Tally NonSignificant Cluster Expression Per MouseID
mouseTallynSig = table(allnSig$MouseID, allnSig$cluster)
mouseTallynSig
dim(mouseTallynSig)
mice.nSig <- data.frame(mouseTallynSig)
sumnSig = rowSums(mouseTallynSig)
sumnSig
## MATCH MISSING ANIMALS BETWEEN SIGNIFICANT VS NONSIGNIFICANT EXCURSION DATASETS IF THEY OCCUR
zeros = rep(0, times=length( setdiff(names(sumSig), names(sumnSig)) ) )
names(zeros) <- setdiff(names(sumSig), names(sumnSig)) 
#zeros

sumnSig <- c(sumnSig, zeros)
sum.NotSig <- sumnSig[order(names(sumnSig))]
mice.sum.NotSig = data.frame(names(sum.NotSig),"nM", sum.NotSig) #nM is not modular
colnames(mice.sum.NotSig) <- c("Var1", "Var2", "Freq")
head(mice.sum.NotSig)
## MERGE ALL SIG MODULE COUNTS WITH SUMMED NONSIG CLUSTER COUNT DATA
head(mice.Sig)
data = rbind(mice.Sig, mice.sum.NotSig)

## OR if all clusters are significant modules
#data = mice.Sig

rownames(data) <- c(1:nrow(data))
colnames(data) <- c("MouseID", "Module", "Freq")
head(data)
tail(data)
## SAVE FOR GLM ANALYSIS OF GENOTYPE, SEX 
info = as.vector( unlist( strsplit( as.vector(data$MouseID), "_") ) )
mouse = info[ seq(from=1, to=length(info), by= 4) ]
state = info[ seq(from=2, to=length(info), by= 4) ]
sex = info[ seq(from=3, to=length(info), by= 4) ]
phase = info[ seq(from=4, to=length(info), by= 4) ]
data$mouse = mouse
data$state = state
data$sex = sex
data$phase = phase

# make mouse numbers unique #
library(dplyr)

data$mouse <- as.numeric(data$mouse)
data <- data %>%
	mutate(mouse=ifelse(state=="72hr fast + 12hr refeed",mouse + 100,mouse))
	
data <- data %>%
	mutate(mouse=ifelse(state=="72hr fast + 1 week refeed",mouse + 100,mouse))	
	

head(data)

save(data, file="Modular_FFR_ExcursionFrequencyPerMouseWithFactors_withPhase.Rdata")


# END

############################################################################################################################################################################################################################################################################################################
## THIS ANALYSIS MIGHT NOT BE RELEVANT FOR THE CURRENT WORKFLOW AS WE ARE NOT USING THE MODULE GROUP ASSIGNMENTS
load('~/Dropbox (GreggLab)/Alicia/DeepFeats_ARC_0.5/ModularANDnonmodular_ARC_Corr_q0.1_ExcursionFrequencyPerMouseWithFactors_withPhase.Rdata')

head(data)

modTOcluster = read.delim(file="~/Dropbox (GreggLab)/Alicia/DeepFeats_ARC_0.5/moduleTOgroupAssignments_12groups_AggregatedModules_col.txt")

head(modTOcluster)
tail(modTOcluster)

#########################
# FUNCTION

aggregrateModule <- function(d, modTOcluster) { 
	
	#d = data
	alldata = c()
	
	for ( i in 1:length( unique(modTOcluster$Group) ) ) {
		
		#i = 1
		d1 = modTOcluster[ modTOcluster$Group == i, ]
		d2 = d[d$Module %in% d1$Modules, ]
		
		#print( length(unique(d1$Modules)) )
		#print( length(unique(d2$Module)) )
		
		#head(d2)
		
		d2.agg = aggregate(d2$Freq, by=list(Category=d2$MouseID), FUN=sum)
		d2.agg$group <- unique(modTOcluster$Group)[i]
		colnames(d2.agg) <- c("MouseID", "Freq", "module.Group")
		head(d2.agg)
		alldata = rbind(alldata, d2.agg)
	
	}
	
	return(alldata)

}
########################

result = aggregrateModule(d=data, modTOcluster=modTOcluster)
head(result)
## SAVE FOR GLM ANALYSIS OF GENOTYPE, SEX 
info = as.vector( unlist( strsplit( as.vector(result$MouseID), "_") ) )
geno = info[ seq(from=3, to=length(info), by= 5) ]
geno = gsub("/", "", geno) #remove /
sex = info[ seq(from=4, to=length(info), by= 5) ]
phase = info[ seq(from=5, to=length(info), by= 5) ]
result$phase = phase
result$geno = geno
result$sex = sex
head(result)
tail(result)

save(result, file="Modular_ARC_Corr_AggregatedModules_12groups_ExcursionFrequencyPerMouseWithFactors_withPhase.Rdata")


