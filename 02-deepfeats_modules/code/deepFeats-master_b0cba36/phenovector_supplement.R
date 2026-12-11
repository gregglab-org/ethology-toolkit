############################################
#THIS CODE CAPTURES EXTRA FEATURES FOR THE EXCURSION PHENOVECTORS
############################################
#head(exTable) #from buildPhenovectors function
#tail(exTable)

# names_of_default_features = c('x.n','x.mean','x.sd','x.median','x.trimmed','x.mad','x.min',	
#                               'x.max','x.range','x.skew','x.kurtosis','x.se',	'x.entropy',	
#                               'y.n','y.mean','y.sd','y.median','y.trimmed','y.mad','y.min','y.max',	
#                               'y.range','y.skew','y.kurtosis','y.se','y.entropy','totalDistance',
#                               'meanVelocity','maxVelocity','sdVelocity', 
#                               
#                               "totalNumber_Velocity1Bouts", "meanDuration_Velocity1Bouts", "totalNumber_Velocity2Bouts",
#                               "meanDuration_Velocity2Bouts", "totalNumber_Velocity3Bouts", "meanDuration_Velocity3Bouts", 
#                               "totalVelocityChanges",
#                               
#                               'pot1_visits','pot2_visits','pot3_visits','pot4_visits',
#                               'tunnelzone_visits','tunnelentry_visits','center_visits','wall_visits',
#                               'pot1_meanDuration','pot2_meanDuration','pot3_meanDuration','pot4_meanDuration',
#                               'tunnelzone_meanDuration','tunnelentry_meanDuration','center_meanDuration',
#                               'wall_meanDuration','start.time','phase')

names_of_default_features = c("length",	"x.mean",	"x.sd",	"x.median",	"x.trimmed",	"x.mad",	
                              "x.min", "x.max",	"x.range",	"x.skew",	"x.kurtosis",	"x.se",	
                              "x.entropy",	"y.mean", "y.sd",	"y.median",	"y.trimmed",	
                              "y.mad",	"y.min",	"y.max",	"y.range", "y.skew",	"y.kurtosis",	
                              "y.se",	"y.entropy",	"totalDistance",	"meanVelocity",	
                              "maxVelocity",	"sdVelocity",	
                              
                              "totalNumber_Velocity1Bouts",	"meanDuration_Velocity1Bouts",	
                              "totalNumber_Velocity2Bouts",	"meanDuration_Velocity2Bouts",	
                              "totalNumber_Velocity3Bouts",	"meanDuration_Velocity3Bouts",	
                              "totalVelocityChanges",	
                              
                              "pot1_visits",	"pot2_visits",	"pot3_visits",	"pot4_visits",	
                              "tunnelzone_visits",	"tunnelentry_visits",	"center_visits",	
                              "wall_visits",	"pot1_meanDuration",	"pot2_meanDuration",	
                              "pot3_meanDuration",	"pot4_meanDuration",	"tunnelzone_meanDuration",	
                              "tunnelentry_meanDuration",	"center_meanDuration",	"wall_meanDuration",	
                              "start.time",	"phase")#,	"pause.before",	"pause.after")


#######################################################################
#CAPTURE EXTRA FEATURES WRAPPERS
#
########################################################################
captureDistanceVelocity = function( exTable) {
  
  #exTable = exTable
  
  #select data of interest
  #tcols = c("RecordingTime","Distance", "Velocity", "Moving", "NotMoving", "SectorEntry", "Sector1", "Sector2", "Sector3", "Sector4", "Pot1", "Pot2", "Pot3", "Pot4", "Center", "Intermediate", "Wall", "inArena", "inTunnel", "inTunnelEntry", "inTunnelZone", "Gear", "TZ")
  #extd = exTable[, (colnames(exTable) %in% (tcols))] 
  #head(extd)
  
  #COLLECT DISTANCE (cm)
  totalDistance = sum(exTable$Distance)
  totalDistance = sum(exTable$Distance, na.rm = TRUE)
  namesDistance = "totalDistance"
  
  #VELOCITY
  # meanVelocity = mean(exTable$Velocity)
  # maxVelocity = max(exTable$Velocity)
  # sdVelocity = sd(exTable$Velocity)
  meanVelocity = mean(exTable$Velocity, na.rm = TRUE)
  maxVelocity = max(exTable$Velocity, na.rm = TRUE)
  sdVelocity = sd(exTable$Velocity, na.rm = TRUE)
  velocity = c(meanVelocity, maxVelocity, sdVelocity)
  namesVel = c("meanVelocity", "maxVelocity", "sdVelocity")
  
  #Collect Data
  allnames = c(namesDistance, namesVel)
  outDV = c(totalDistance, velocity)
  names(outDV) = allnames
  
  return(outDV)
  
}#end of function


#######################################################################
#FUNCTION TO GET GEAR BOUT DATA
########################################################################
#GET GEAR BOUT DATA

gearBouts = function(exTable) {
  
  #exTable = exTable
  #head(exTable)
  ######## extract gear bouts and lengths ############
  gears<- exTable$Gear
  
  #gear 1 #head(gb1) #head(gb1$lengths) #head(gb1$values) head(gb1L3)
  gb1<- rle(gears==1)
  gb1L <- as.numeric(gb1$lengths[gb1$values])
  gb1L3<- subset(gb1L,gb1L>=2)# a gear is defined by from 2 or more frames
  GB1<- length(gb1L3)
  
  #gear 2
  gb2<- rle(gears==2)
  gb2L <- as.numeric(gb2$lengths[gb2$values])
  gb2L3<- subset(gb2L,gb2L>=2)# a gear is defined by from 2 or more frames
  GB2<- length(gb2L3)
  
  #gear 3
  gb3<- rle(gears==3)
  gb3L <- as.numeric(gb3$lengths[gb3$values])
  gb3L3<- subset(gb3L,gb3L>=2)# a gear is defined by from 2 or more frames
  GB3<- length(gb3L3)
  
  #bring data together
  gb1L3<-as.matrix(gb1L3) 
  gb2L3<-as.matrix(gb2L3) 
  gb3L3<-as.matrix(gb3L3) 
  gbL3<- rbind(gb1L3,gb2L3,gb3L3)
  G1<- as.matrix(rep(1,GB1))
  G2<- as.matrix(rep(2,GB2))
  G3<- as.matrix(rep(3,GB3))
  G<- rbind(G1,G2,G3)
  gearMatrix <- data.frame(G,gbL3)
  colnames(gearMatrix) <- c("Gears", "BoutLength")
  
  #head(gearMatrix)
  
  #Gear Summary
  TotalGear1Bouts = nrow(gearMatrix[gearMatrix$Gears == 1,])
  MeanGear1Length = mean(gearMatrix[gearMatrix$Gears == 1,2])
  
  TotalGear2Bouts = nrow(gearMatrix[gearMatrix$Gears == 2,])
  MeanGear2Length = mean(gearMatrix[gearMatrix$Gears == 2,2])
  
  TotalGear3Bouts = nrow(gearMatrix[gearMatrix$Gears == 3,])
  MeanGear3Length = mean(gearMatrix[gearMatrix$Gears == 3,2])
  
  TotalGearChanges = nrow(gearMatrix)
  
  #output
  outputG = c(TotalGear1Bouts, MeanGear1Length, TotalGear2Bouts, MeanGear2Length, TotalGear3Bouts, MeanGear3Length, TotalGearChanges)
  #names(outputG) = c("TotalGear1Bouts", "MeanGear1Length", "TotalGear2Bouts", "MeanGear2Length", "TotalGear3Bouts", "MeanGear3Length", "TotalGearChanges")
  names(outputG) = c("totalNumber_Velocity1Bouts", "meanDuration_Velocity1Bouts", "totalNumber_Velocity2Bouts", "meanDuration_Velocity2Bouts", "totalNumber_Velocity3Bouts", "meanDuration_Velocity3Bouts", "totalVelocityChanges")
  outputG[is.nan(outputG)]<-0
  #head(outputG)
  return(outputG)
  
  
}#end of function



#######################################################################
#FUNCTION TO GET NUMBER OF VISITS AND LENGTH OF VISITS IN DIFFERENT ZONES INFO
#Pots(1-4), center, wall, TunnelZone, inTunnelEntry
########################################################################

zoneTracker = function(exTable) {
  
  #exTable = exTable
  
  ######## extract gear bouts and lengths ############
  p1t<- exTable$Pot1
  p2t<- exTable$Pot2
  p3t<- exTable$Pot3
  p4t<- exTable$Pot4
  tzt <- exTable$TZ
  tezt <- exTable$inTunnelEntry
  ct <- exTable$Center
  wt <- exTable$Wall
  
  
  #find visits and length
  p1<- rle(p1t==1)
  p2<- rle(p2t==1)
  p3<- rle(p3t==1)
  p4<- rle(p4t==1)
  tz<- rle(tzt==1)
  tze<- rle(tezt==1)
  c<- rle(ct==1)
  w<- rle(wt==1)
  
  #tally visits and length
  #p1
  p1L <- (as.numeric(p1$lengths[p1$values]))
  p1Lm <- mean(as.numeric(p1$lengths[p1$values]))
  p1V <- length(as.numeric(p1$lengths[p1$values]))
  #p2
  p2L <- (as.numeric(p2$lengths[p2$values]))
  p2Lm <- mean(as.numeric(p2$lengths[p2$values]))
  p2V <- length(as.numeric(p2$lengths[p2$values]))
  #p3
  p3L <- (as.numeric(p3$lengths[p3$values]))
  p3Lm <- mean(as.numeric(p3$lengths[p3$values]))
  p3V <- length(as.numeric(p3$lengths[p3$values]))
  #p4
  p4L <- (as.numeric(p4$lengths[p4$values]))
  p4Lm <- mean(as.numeric(p4$lengths[p4$values]))
  p4V <- length(as.numeric(p4$lengths[p4$values]))
  #tz
  tzL <- (as.numeric(tz$lengths[tz$values]))
  tzLm <- mean(as.numeric(tz$lengths[tz$values]))
  tzV <- length(as.numeric(tz$lengths[tz$values]))
  #tze
  tzeL <- (as.numeric(tze$lengths[tze$values]))
  tzeLm <- mean(as.numeric(tze$lengths[tze$values]))
  tzeV <- length(as.numeric(tze$lengths[tze$values]))
  #center
  cL <- (as.numeric(c$lengths[c$values]))
  cLm <- mean(as.numeric(c$lengths[c$values]))
  cV <- length(as.numeric(c$lengths[c$values]))
  #wall
  wL <- (as.numeric(w$lengths[w$values]))
  wLm <- mean(as.numeric(w$lengths[w$values]))
  wV <- length(as.numeric(w$lengths[w$values]))
  
  #collect data
  visits <- c(p1V, p2V, p3V, p4V, tzV, tzeV, cV, wV)
  meanLengths <- c(p1Lm, p2Lm, p3Lm, p4Lm, tzLm, tzeLm, cLm, wLm)
  meanLengths[is.na(meanLengths)] <- 0 #replace NAs with 0
  zoneNames = c("pot1", "pot2", "pot3", "pot4", "tunnelzone", "tunnelentry", "center", "wall")
  title <- c( paste(zoneNames, "visits", sep="_"), paste(zoneNames, "meanDuration", sep="_") )
  outResults <- c(visits, meanLengths)
  names(outResults) <- title
  #outResults
  
  return(outResults)
  
  
}#end of function
#v178.62.92.29