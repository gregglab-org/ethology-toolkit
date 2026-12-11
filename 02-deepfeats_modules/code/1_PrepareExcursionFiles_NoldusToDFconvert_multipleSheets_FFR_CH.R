rm(list=ls())
library(readxl)
setwd("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/EthovisionTrackedFiles/Raw Data/12hrRefed/Exploration/Male")


# export raw data files from Noldus for each trial
# smoothen data before export
# export data as excel files 

# See Word file "Exporting Raw Data Files from Noldus for Excursion Analysis" for detailed instructions

#### read smoothed raw data tracking file  ######
# Magel2 data shown as example, adjust code for your dataset, make sure you are selecting the correct rows from your data file for the parameters you need (i.e. phase, mouse, age, ...), make sure the column numbers and names for "Recording Time, X,X, Distance,...." correspond to the correct columns in your data files!

####################################
#Open files
####################################
Files <- list.files("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/EthovisionTrackedFiles/Raw Data/12hrRefed/Exploration/Male", pattern="*.xlsx", full.names=F)
Files
files<- c(1:length(Files))
namefile = "FFR_1wkRefed_" #pick a name to add to the output file name


for(i in 1:length(files)){
	#i=1
	#j=1
	Sheets<-readxl::excel_sheets(Files[i])
	Sheets<-as.list(Sheets)
	for(j in 1:length(Sheets)){
	Trial<- as.data.frame(read_excel( Files[i], sheet=Sheets[[j]] ) )
	head(Trial, 40)
	dim(Trial)
	
	###################################
	#MetaData Capture
	###################################
	metaDataRange = c(1: as.numeric(colnames(Trial)[2]) )
	
	meta <- Trial[metaDataRange, c(1,2)]
	sex<- meta[ grepl("Sex", meta[,1]) , 2] # identify the phase
	phase<- meta[ grepl("Phase", meta[,1]) , 2] # identify the phase
	state<- meta[ grepl("state", meta[,1]) ,2] #identify the state either "State" or "state"
	age<- c("Adult") #find age
	mouse <- meta[ grepl("^ID", meta[,1]) , 2] # identify the mouse ID either "Animal ID" or "^ID"
	treatment <- "none"
	appearance <- meta[ grepl("Appearance", meta[,1]) , 2] #when did the animal first have all four paws on the platform either "Latency to emerge" or "Appearance"
	
	
	###################################
	#Primary Data Formatting
	###################################
	d = Trial[-( metaDataRange[ c(1: ( max(metaDataRange)-3 ))] ), ] #remove metadata columns, but keep headers
	head(d)
	
	colnames(d) <- as.vector(d[1,]) #replace header
	d2 = d[-c(1,2), -c(1, ncol(d))]#remove extra header lines, trial time column and extra result column
	head(d2)
	
	d2 <- d2[,-c(24:33)] # remove column with coordinate information
	
	#####replace header with DeepFeats standard
	colnames(d2)<- c("RecordTime","X","Y","Area", "Areachange", "Elongation", "Velocity","inTunnel","inTunnelEntry","inTunnelZone","inArena","Pot1","Pot2","Pot3","Pot4","Sector1","Sector2","Sector3","Sector4","SectorEntry","Center","Intermediate","Wall","Distance","Moving","NotMoving") # make sure the order is corrected for your data files
	rownames(d2)<- c(1:nrow(d2))
	head(d2)
	
	
	###################################
	#Place Data into Final Format
	###################################
	RecordingTime<- as.numeric( d2$RecordTime )
	X<- as.numeric(d2$X)
	Y<- as.numeric(d2$Y)
	Distance<- as.numeric(d2$Distance)
	Velocity<- as.numeric(d2$Velocity)
	Moving<- as.numeric(d2$Moving)
	NotMoving<- as.numeric(d2$NotMoving)
	SectorEntry<- as.numeric(d2$SectorEntry)
	Sector1<- as.numeric(d2$Sector1)
	Sector2<- as.numeric(d2$Sector2)
	Sector3<- as.numeric(d2$Sector3)
	Sector4<- as.numeric(d2$Sector4)
	Pot1<- as.numeric(d2$Pot1)
	Pot2<- as.numeric(d2$Pot2)
	Pot3<- as.numeric(d2$Pot3)
	Pot4<- as.numeric(d2$Pot4)
	Center<- as.numeric(d2$Center)
	Intermediate<- as.numeric(d2$Intermediate)
	Wall<- as.numeric(d2$Wall)
	inArena<- as.numeric(d2$inArena)
	inTunnel<- as.numeric(d2$inTunnel)
	inTunnelEntry<- as.numeric(d2$inTunnelEntry)
	inTunnelZone<- as.numeric(d2$inTunnelZone)
	
	
	Total<- cbind(RecordingTime,X,Y,Distance,Velocity,Moving,NotMoving,SectorEntry,Sector1, Sector2,Sector3,Sector4,Pot1,Pot2,Pot3,Pot4,Center,Intermediate,Wall,inArena, inTunnel,inTunnelEntry,inTunnelZone)
	Total<- data.frame(Total)
	head(Total)
	
	###################################
	#Further Formatting Function
	###################################
	finalOut = furtherFormatting(trial = Total)
	
	###################################
	#Add Meta Data
	###################################
	finalOut$Mouse<- mouse
	finalOut$Age<- age
	finalOut$Phase<- phase
	finalOut$State<- state
	finalOut$Treatment <- treatment
	finalOut$Appear <- appearance
	finalOut$Sex <- sex
	head(finalOut)
	tail(finalOut)
	dim(finalOut)
	

	# one file for each mouse is generated and saved in working directory
	write.table(finalOut, file= paste(namefile,age,state,"ID",mouse,phase,".txt", sep="_"), sep="\t" ) 
}	
}
	
###################################################
#FUNCTION further formatting
###################################################

furtherFormatting<- function(trial) {
	
	#trial = Total
	#head(trial)
	Times<- as.numeric(trial$RecordingTime)
	Tunnel<- as.numeric(trial$inTunnel)
	trialt<- cbind(Times,Tunnel)
	trialt[is.na(trialt)]<-1
	one <- subset(trialt,trialt[,2]==1)
	zero <- subset(trialt,trialt[,2]==0)
	both <- rbind(one,zero)
	trialt<- both[order(both[,1]),]
	trialt<- data.frame(trialt)
	
	####### times before excursion starts ( in Tunnel )########
	tunnel<- c()
	alltunnel<- c()
	for(i in 1: (nrow(trialt)-1)){
		if(( trialt[i,2]==1) & (trialt[i+1,2]==0)) {
			trialt[i,]-> tunnel
			
			alltunnel<- rbind(alltunnel, tunnel)
			}
	
			}
			alltunnel
			
	###### select all excursion start times ###########		
	start<- c()
	allstart<- c()
	for(i in 1: (nrow(trialt)-1)){
		if(( trialt[i,2]==1) & (trialt[i+1,2]==0)) {
			trialt[i+1,]-> start
			
			allstart<- rbind(allstart, start)
			}
			}
			allstart
			
	######## select all excursion end times ############# 
	end<- c()
	allend<- c()
	#allStart<- c()
	
	for(i in 1: (nrow(trialt)-1)){
			
		if(( trialt[i,2]==0) & (trialt[i+1,2]==1)) {
			trialt[i+1,]-> end		
			allend<- rbind(allend, end)
			}
				}
			allend
			if(is.null(allend)) {
			tail(trialt,1)->fend
			allend<- rbind(allend,fend)
			}
			if(nrow(allend)<nrow(allstart)){
				tail(trialt,1)->fend
				allend<- rbind(allend,fend)
			}
	
	####### find coordinates for inTunnel #########
	Tunnel <- as.matrix(alltunnel)
	t<- as.numeric(Tunnel[1,1])
	tunnel<- subset(trial, trial$RecordingTime==t)
	tun<- as.matrix(tunnel)
	Xtun <- as.numeric(tun[,2])
	Ytun <- as.numeric(tun[,3])
	
	##### replace "-" in X,Y with inTunnel coordinates #####
	
	trialX<- as.numeric(as.matrix(trial$X))
	trialX[is.na(trialX)]<- Xtun
	trialY<- as.numeric(as.matrix(trial$Y))
	trialY[is.na(trialY)]<- Ytun
	trial$X<-trialX
	trial$Y<-trialY
	
	###### Velocity #############
	trialvelo<- as.numeric(as.matrix(trial$Velocity))
	trialvelo[is.na(trialvelo)]<- 0
	trialvelo[trialvelo<=5]<-1
	trialvelo[trialvelo>5 & trialvelo<= 15]<-2
	trialvelo[trialvelo>15]<-3
	velo<- trialvelo
	   for (i in 2:(length(velo)-1)) {
	  if (velo[i]!=velo[i-1] & velo[i-1]==velo[i+1]) velo[i] <- velo[i-1]
	}
	trial$Gear<-velo  
	
	### TZ-TE #####
	
	TZ <- trial$inTunnelZone-trial$inTunnelEntry	
	TZ[is.na(TZ)]<-0	
	trial$TZ<-TZ		
	head(trial)
	        		
	###### Excursions ##########
	
	Excurse<- cbind(allstart,allend) 
	ExcTime<- as.matrix(Excurse[,c(1,3)])
	colnames(ExcTime)<- c("StartTime","EndTime")
	rownames(ExcTime)<- c(1:nrow(ExcTime))
	
	Excursion<- c()
	ex<- c(1:nrow(ExcTime))
	for(i in 1:nrow(ExcTime)){
		Exc<- subset(trial, trial[,1]>=as.numeric(ExcTime[i,1]) & trial[,1]<= as.numeric(ExcTime[i,2]))
		if(sum(Exc[,25])>0){
			if(nrow(Exc)>9){
			Exc$Excursion<- ex[i]	
		Excursion<- rbind(Excursion,Exc)
		}
		}
		}
	EXCT<- Excursion[,1]
	
	TUNNEL<- trial[!(trial[,1] %in% EXCT),]
	TUNNEL$Excursion<-0	
	
	ALL<- rbind(Excursion,TUNNEL)
	head(ALL)	
	FINAL<- ALL[order(ALL[,1]),]
		
	FINAL<-FINAL[1:45000,] # select data for 25min of trial
	dim(FINAL)
	head(FINAL)
	
	return(FINAL)
}
