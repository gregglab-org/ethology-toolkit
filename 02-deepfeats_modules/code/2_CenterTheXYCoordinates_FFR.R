#############################
#Procrustes Transformation of XY Coordinates Puts Every tracking file in the same coordinate
#space as the first file of the first folder opened by the code in AllCombinedDataFiles
#were done later and tracked at this position
#Eleanor's original script adjusted by Chris
#############################
rm(list=ls())
setwd("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/EthovisionTrackedFiles/Raw Data/test") #output

#raw data files
#Folders<-  list.dirs(path = "~/Dropbox (GreggLab)/PROJECTS/TransitionsToMatIndep/Coni/ExcursionFilesAndPlots/AllCombinedDataFiles", full.names = TRUE, recursive = FALSE)

files<-  list.files(path = "~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/EthovisionTrackedFiles/Raw Data/test", pattern="*.txt", full.names = F, recursive = FALSE)
files 
length(files)

for(i in 1:length(files)){
	#i = 18
	table<- read.delim(files[i])
	head(table)
	files[i]
	table$Xc = table$X - table$X[1] #center X by first recording position
	table$Yc = table$Y - table$Y[1] #center Y to first recording position
	head(table)
	tail(table)
	 write.table(table, file=paste("alignedCoordinates", files[i], sep="_"),sep="\t")
}

