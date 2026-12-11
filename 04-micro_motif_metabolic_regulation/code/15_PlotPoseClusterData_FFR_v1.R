library(ggplot2)
library(Rmisc)
library(stringr)

#######################
#PLOT THE EXPRESSION DATA FOR Clusters OF INTEREST
#######################
setwd("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/ClusterPlots")


#######################
#LOAD RAW DATA
#######################
Clustering <- read.csv(file="~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/MouseTrackingModels/pose_clustering_3frames/cluster_count_dataframes/clustering_21.csv")

head(Clustering)
dim(Clustering)


# keep only rows with no missing values
Clustering <- Clustering[complete.cases(Clustering), ]
dim(Clustering)

# change Female Fed ID 6 to 26

Clustering$Mouse.ID[Clustering$Mouse.ID == 6 & Clustering$Sex == "Female"] <- 36
Clustering$Mouse.ID[Clustering$Mouse.ID == 2 & Clustering$Sex == "Female"] <- 26

# Clustering[Clustering$Mouse.ID == 26,]

# Add 100 to Refed Mouse.IDs to make IDs unique

Clustering$Mouse.ID <- as.numeric(Clustering$Mouse.ID)
Clustering <- Clustering %>%
	mutate(Mouse.ID=ifelse(Fasting.state=="72hr fast + 12hr refeed",Mouse.ID + 100,Mouse.ID))
	
Clustering <- Clustering %>%
	mutate(Mouse.ID=ifelse(Fasting.state=="72hr fast + 1 week refeed",Mouse.ID + 100,Mouse.ID))	

length(unique(Clustering$Mouse.ID))


library(dplyr)

df = Clustering

# Find Mouse.IDs with conflicting Sex values
conflicts <- df %>%
  group_by(Mouse.ID) %>%
  summarise(n_sex = n_distinct(Sex)) %>%
  filter(n_sex > 1)

# Show the actual rows for those IDs
df_conflicts <- df %>% filter(Mouse.ID %in% conflicts$Mouse.ID)

df_conflicts


# remove Mouse.ID 3 because mouse did not appear during Exploration phase

#Clustering[Clustering$Mouse.ID == 3,]
Clustering = Clustering[!Clustering$Mouse.ID == 3,]
Clustering = Clustering[!Clustering$Mouse.ID == 11,]

length(unique(Clustering$Mouse.ID))

# Make cluster.ID a factor
Clustering$cluster.ID <- as.factor(Clustering$cluster.ID)
class(Clustering$cluster.ID)

# Clustering$Mouse.ID <- as.factor(Clustering$Mouse.ID)
# class(Clustering$Mouse.ID)



# Remove cluster -1 (mice not present)
Clustering = Clustering[!Clustering$cluster.ID == -1,]



 #This is the raw cluster frequency data for each mouse
 
#####################
#DATA MUNGING
#ADD ANY FACTORS THAT YOU NEED TO SELECT ON

data = Clustering
head(data)

data$cluster.counts = as.numeric(data$cluster.counts)

#######################
#CHOOSE THE DATA AND MODULES OF INTEREST FOR MAKING PLOTS
#######################	
	# sexin = "Male"
	phasein = "Foraging"
	modules = unique(data$cluster.ID) 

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
	datain = data[data$Phase == phasein,]
	# datain = datain[datain$Sex == sexin,]
	datain = datain[datain$cluster.ID== module,]
	
	head(datain,20)
	
	#########################
	#MAKE A PLOT
	#########################
	title = paste(phasein, "PoseCluster",module, sep="_")
	print(title)
	
	##CREATE THE DATA FOR THE PLOT
	#Set the parameters (eg. diet and genotype)
	sum = summarySE(datain,
	                measurevar="cluster.counts",
	                groupvars=c("Fasting.state"))
	                
	#rename state column   
	           
	sum$Fasting.state[sum$Fasting.state == "Fed"] <- "1_Fed"
	sum$Fasting.state[sum$Fasting.state == "24hr fast"] <- "2_24hr fast"
	sum$Fasting.state[sum$Fasting.state == "72hr fast"] <- "3_72hr fast"
	sum$Fasting.state[sum$Fasting.state == "72hr fast + 1 week refeed"] <- "5_72hr fast + 1 week refeed"
	sum$Fasting.state[sum$Fasting.state == "72hr fast + 12hr refeed"] <- "4_72hr fast + 12hr refeed"
	
	sum
	
	#make the plot 
	pdf( file= paste("FFR Pose Cluster Plot", title, "Rplot.pdf", sep="_"), width =4, height=4 ) #set the title
	pd = position_dodge(.2)
	print( 
		ggplot(sum, aes(x= as.factor(Fasting.state),
	                y=cluster.counts,
	                color=Fasting.state)) +
	    geom_errorbar(aes(ymin=cluster.counts-se,
	                      ymax=cluster.counts+se),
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