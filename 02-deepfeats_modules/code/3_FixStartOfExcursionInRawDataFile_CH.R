


##################################
# CORRECTING FILES IN CASE EXCUSION 1 HAS ALREADY STARTED AT BEGINNING OF TRIAL
##################################

# in some cases the mouse is already on the platform instead of in the housing cage at the beginning of the trial (mostly affects Foraging phase trials).
# in these cases the "inTunnel" column used for detecting start and end timepoints of excursions is showing a "0" in the first row. Normally it would be NA because the mouse has not been detected yet. To correctly start the first excursion we replace the "0" in row 1 in the "inTunnel" column with a "1".
# The first excursion will now begin on row 2. 




setwd("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/EthovisionTrackedFiles/Raw Data/AllFFR_AlignedCoordinateFiles") # select the folder with the raw data files you want to replace

select = "aligned*"
filenames <- list.files("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/EthovisionTrackedFiles/Raw Data/AllFFR_AlignedCoordinateFiles", pattern=select, full.names=TRUE)#put behavior data for all mice in this folder
filenames
	
for (ff in 1: length(filenames) ) {
	#ff=1
	d = c() #clear d
	#load(filenames[ff])
	d= read.delim(filenames[ff])
	head(d)
	if(is.na(d$inTunnel[1])==FALSE){
		print(filenames[ff])
		d$inTunnel[1]<- c(1) # select inTunnel column
		print(head(d)) #check if inTunnel column is 1 in the first row
		n1 = as.vector(unlist( (  strsplit(filenames[ff], "/")    [[1]][11]) )) #adjust path length to correctly name the file with original name
		nameOut = as.vector ( strsplit(n1, "_.txt")[[1]][1] )
		write.table(d, file= paste(nameOut,".txt", sep="_"), sep="\t" ) 
		}
	
	}
	