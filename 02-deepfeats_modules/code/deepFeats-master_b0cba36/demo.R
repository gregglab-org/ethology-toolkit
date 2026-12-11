
#load the app
rm(list = ls())
app_folder = "~/Dropbox (GreggLab)/DeepFeatsApp/Modular/deepFeats-master_b0cba36_usedForSciencePaper/"
setwd(app_folder)
source("deepFeats.R")


####################################################
####################################################

#TO START A BRAND NEW DEEPFEATS SESSION:
#call deepFeats() with no arguments -
#this will open the app from scratch, where you will be prompted to upload files.
#when you close the browser tab, a deepFeats_session object will be returned
#which can be passed to future calls to deepFeats(). 
#Be sure to press 'save progress' within the app before you exit.
#!!!!!!!!!!!!!!!!!! IMPORTANT !!!!!!!!!!!!!!!!!!!!!!!!!!!
#always exit the app by closing the browser tab, otherwise the session won't be returned.
#don't press 'stop' in Rstudio
session = deepFeats()

#------- or ----------
####################################################
#call read_deepfeats_Files() to read files and 
#call make_deepFeats_sessioin() to prepare a new deepFeats_session object to pass to deepFeats().
#THIS IS AN ALTERNATIVE TO USING THE FILE UPLOAD UI -
#the advantage is increased speed and reliability - 
#shiny's file upload system can be buggy when uploading hundreds of files.
app_folder = "~/Desktop/R/ShinyTests/deepFeats/deepFeats/"
setwd(app_folder)
source("deepFeats.R")

load('~/GreggLab Dropbox/Coni Hoerndli/DeepFeatsApp/Modular/deepFeats-master_b0cba36_usedForSciencePaper/FFR_correctedFilesAndOddMouseRemoved_121125.Rdata')
#if RStudio does not recogize the session:
> class(session)="deepFeats_session"
> deepFeats(session)
#or
> session = deepFeats(deepFeats_session)



#read dataframe files
data_folder = "~/Dropbox (GreggLab)/NestedModuleAnalysis/WT_ThDdcData_AlignedCoordinatesWithPots/Exploration/"
setwd(data_folder)
filenames = list.files(pattern = "alignedCoordinates")[7:16]
data_frames = read_deepfeats_files(filenames)
#optional applet for adding smoothed columns to dataframes
data_frames = smoother_applet(data_frames)

#make a deepfeats session out of the dataframes
session = make_deepFeats_session(data_frames)

setwd(app_folder)
source("deepFeats.R")
#use a statement like this to continually update the same session
session = deepFeats(session)









####################################################
####################################################
#USING AND SAVING SESSION OBJECTS

#session objects are large lists that include all the data stored by the app.
#most elements can be safely ignored (but not deleted).
#sessions have a custom print function that summarizes their contents:
print(session)

#SAVING SESSIONS AND THE $inputdata ELEMENT:
#the easiest way to save sessions is to just save() and load() the entire session object.
#however, if you're using a lot of data and/or keeping track of many sessions, 
#you might not want to save all of the raw data.

#to save smaller files, just remove the raw data and add it back later
#when you load the session again, using just_read_files():
session$inputdata = NULL #remove raw data
setwd("~/Desktop/")
save(session, file = "session.Rdata")

load("session.Rdata", verbose = TRUE)

data_folder = "/Volumes/Lexar/ThWtDdc_data/ThWtDdc_MalesAndFemales_ForagingFiles/"
setwd(data_folder)
filenames = list.files(pattern = "alignedCoordinates")

#repopulate the raw data
session$inputdata = just_read_files(filenames)



####################################################
####################################################
#GETTING RESULTS FROM SESSIONS

#since not all elements in the session list are relevent to users,
#there are some convenience functions for extracting the relevant results.
#the most important downloadable data in the app are the dataframes from the clustering results -
#you can also get them from the session using the get_clustering_results() function.

clustering_results = get_clustering_results(session)


#get the cluster preview data for making boxplots:
#if you tested multiple parameter settings, you can say which results you want in the "parameters" argument.
#parameters are named like "scaling_axis=col;clust_method=ward.D2;min_size=10;treecut=hybrid;deepsplit=4"
#just give a string that identifies a paramter setting, 
#like "col", "split=3", "size=10;split=4" <- separate by semicolons.
#if there are multiple matches the function will return a list
preview = get_cluster_preview_boxplot_data(session)
#or
preview = get_cluster_preview_boxplot_data(session, "split=4")


#more convenience functions can be added, 
#but in the meantime any data (like threshold preview results or permutation tests)
#can be found in the session object with a little digging.



