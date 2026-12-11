library(ggplot2)
library(Rmisc)
library(stringr)

#######################
#PLOT THE EXPRESSION DATA FOR MODULES OF INTEREST
#######################
setwd("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/ModulePlots")


#######################
#LOAD RAW DATA
#######################
load('~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/FFR_IndividualModuleExpression.RData',verbose=T)
 #This is the raw module frequency data for each mouse


#####################
#DATA MUNGING
#ADD ANY FACTORS THAT YOU NEED TO SELECT ON
head(data)
library(Rmisc)
#######################
#CHOOSE THE DATA AND MODULES OF INTEREST FOR MAKING PLOTS
#######################	
	phasein = "Foraging"
	modules = unique(data$Module) 

#######################
#MAKE THE PLOTS
#saved as pdf files in the working directory
#######################	
	
for (i in 1:length(modules)) {
	
	#####################
	#SUBSET TARGET DATA FOR ANALYSIS
	#####################
	#i=2
	module = modules[i]
	datain = data[data$phase == phasein,]
	datain = datain[datain$Module== module,]
	
	head(datain,20)
	
	#########################
	#MAKE A PLOT
	#########################
	title = paste(phasein, "Module",module, sep="_")
	print(title)
	
	##CREATE THE DATA FOR THE PLOT
	#Set the parameters (eg. diet and genotype)
	sum = summarySE(datain,
	                measurevar="Freq",
	                groupvars=c("state"))
	                
	#rename state column   
	           
	sum$state[sum$state == "Fed"] <- "1_Fed"
	sum$state[sum$state == "24hr fast"] <- "2_24hr fast"
	sum$state[sum$state == "72hr fast"] <- "3_72hr fast"
	sum$state[sum$state == "72hr fast + 1 week refeed"] <- "5_72hr fast + 1 week refeed"
	sum$state[sum$state == "72hr fast + 12hr refeed"] <- "4_72hr fast + 12hr refeed"
	
	sum
	
	#make the plot 
	pdf( file= paste("FFR Module Plot", title, "Rplot.pdf", sep="_"), width =4, height=4 ) #set the title
	pd = position_dodge(.2)
	print( 
		ggplot(sum, aes(x= as.factor(state),
	                y=Freq,
	                color=state)) +
	    geom_errorbar(aes(ymin=Freq-se,
	                      ymax=Freq+se),
	                   width=.2, linewidth=0.7, position=pd) +
	    geom_point(shape=15, size=3, position=pd) +
	    theme_bw() +
	    theme(
	          axis.title.y = element_text(vjust= 1.8),
	          axis.title.x = element_text(vjust= -0.5),
	          axis.title = element_text(face = "bold")) +
	          ggtitle(title) +
	    scale_color_manual(values = c("#bb7115","#26a9e0","#233d4d","#7ba882","#006838"))
	    )
	    
	 dev.off()   
	 
 }