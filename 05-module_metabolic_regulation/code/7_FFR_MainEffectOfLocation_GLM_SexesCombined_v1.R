# Main effect of Location

LocFeats<- read.delim(file="~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/FFR_LocationFeatures.txt")

head(LocFeats)
df <- LocFeats
df$State[df$State == "Fed"] <- "1_Fed"
df$State[df$State == "24hr fast"] <- "2_24hrFasted"
df$State[df$State == "72hr fast"] <- "3_72hrFasted"
df$State[df$State == "72hr fast + 12hr refeed"] <- "4_72hrFasted_12hrRefed"
df$State[df$State == "72hr fast + 1 week refeed"] <- "5_72hrFasted_1wkRefed"

# Load dplyr
#detach("package:plyr")
library(dplyr)


zz = df



head(zz)
rownames(zz) <- 1:nrow(zz)
feats = c(6:11)
CC = c()

for (i in 1:nrow(zz)){
	#i=1
	ff <- zz[i,]
	
	for (j in 1:length(feats)){
	#j=3
	cc<- ff[1:5]
	cc$Time <- ff[,feats[j]]
	cc$Location <- colnames(ff[feats[j]])	
	CC <- rbind(CC,cc)	
	}
}

CC
CC$cumTime <- as.numeric(CC$Time)
head(CC,10)

# select age group
data1 <- CC#[CC$Sex == "Female",] # wenn testing both sex together  data1 <- CC#[CC$Sex == "Female",]
data1 <- data1[data1$Phase == "Foraging",]
data1$Location <- as.factor(data1$Location)

data1$logCumTime <- log10(data1$cumTime)
head(data1)

data1$logCumTime[data1$logCumTime== "-Inf"] <- 0.0000001

# # GLM both sexes
model0 <- glm(logCumTime ~ Sex+Location+State+Sex:Location+State:Sex+Location:State , family="gaussian", data= data1)
model1 <- glm(logCumTime ~ Sex+Location+State+Sex:Location+State:Sex , family="gaussian", data= data1)

test = (anova(model0,model1, test="Chisq") )
	test
	summary(model0)

# ######## OR #############	
# # GLM one sex only
# model0 <- glm(logCumTime ~ Location+State+Location:State, family="gaussian", data= data1)
# model1 <- glm(logCumTime ~ Location+State, family="gaussian", data= data1)

# test = (anova(model0,model1, test="Chisq") )
	# test
	# summary(model0)	

##########################
setwd("~/GreggLab Dropbox/Coni Hoerndli/BehaviorCartography/Coni/FFR_DeepFeats_correctedFilesAndMouseNumbers_December25/LocationEffect_Plots")
	
# Make plots

#detach("package:dplyr")

library("Rmisc")
library("ggplot2")

# For each Group separate (all Locations)

head(data1)

# DataIn = data2[!data2$Location=="TOP",]
DataIn = data1

sum = summarySE(DataIn,  
                measurevar= "logCumTime",                        
                groupvars=c("Location","State"))
sum

target.group = paste(data1$Phase[1],sep="_") #data1$Sex[1]

pdf( file= paste("LocationPlots_ByLocation_fiveColor_log10_SexesCombined",target.group, "Rplot.pdf", sep="_"), width =8, height=8 ) #set the title
pd = position_dodge(.6)
print( 
	ggplot(sum, aes(x= as.factor(Location),
                y=logCumTime,                                    #adjust
                color=State)) +          
    geom_errorbar(aes(ymin=logCumTime-se,                        #adjust
                      ymax=logCumTime+se),                       #adjust
                   width=.2, linewidth=0.7, position=pd) +
    geom_point(shape=15, size=2, position=pd) +
    scale_y_log10() +
    theme_bw() +
    theme(
          axis.title.y = element_text(vjust= 1.8),
          axis.title.x = element_text(vjust= -0.5),
          axis.title = element_text(face = "bold")) +
          ggtitle(paste("Title",target.group, sep="_" )) +
    scale_color_manual(values = rep(c("#bb7115","#26a9e0","#233d4d","#7ba882","#006838"),8))
	)
dev.off()


###################
str(data1)

data1$State <- factor(data1$State)
data1$Location <- factor(data1$Location)
data1$Sex <- factor(data1$Sex)

model0 <- glm(
  logCumTime ~ Sex + Location + State +
    Sex:Location + State:Sex + Location:State,
  family = "gaussian",
  data = data1
)


library(ggplot2)

newdat <- expand.grid(
  Location = levels(data1$Location),
  State    = levels(data1$State),
  Sex      = levels(data1$Sex)[1]  # hold Sex constant
)

newdat$pred <- predict(model0, newdata = newdat, type = "response")
quartz()

ggplot(newdat, aes(x = Location, y = pred, color = State, group = State)) +
  geom_line(size = 1) +
  geom_point(size = 2) +
  labs(
    y = "Predicted log(Cumulative Time)",
    title = "Location × State interaction",
    color = "State"
  ) +
  theme_minimal()


quartz()

ggplot(data1, aes(x = Location, y = logCumTime)) +
  stat_summary(fun = mean, geom = "point") +
  stat_summary(fun = mean, geom = "line", aes(group = State)) +
  facet_wrap(~ State) +
  theme_minimal() +
  labs(
    y = "Mean log(Cumulative Time)",
    title = "Observed means by Location and State"
  )
