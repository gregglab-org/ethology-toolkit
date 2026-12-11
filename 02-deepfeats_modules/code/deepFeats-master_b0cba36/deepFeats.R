library(shiny)
library(ipc)
#library(future)
library(shinyjs)
library(psych)
library(DescTools)
library(caret)
library(dynamicTreeCut)
library(dendextend)
library(viridis)
library(clusterRepro)
library(pheatmap)
library(RColorBrewer)
library(parallel)
library(plot3D)
library(e1071)
#library(clusterRepro)
library(ggplot2)
library(gridExtra)
library(qvalue)
library(DT)
library(Rcpp)
library(ggridges)
library(ggpubr)
library(corrplot)
library(Rtsne)
library(colourpicker)
library(Rcpp)
library(shinycssloaders)
library(magick)

make_deepFeats_session = function(list_of_dataframes, modify_columns = NULL){
  cat('.')
  rv = list()
  
  #filenames = input$infiles$datapath
  numfiles = length(list_of_dataframes)
  #list_of_dataframes = list()
  
  common_columns = NULL
  column_factors = list()
  bools = c()
  numerics = c()
  meta = c()
  for(i in 1:numfiles){
    # fileDataframe = read.delim(filenames[i], stringsAsFactors = FALSE)
    # rownames(fileDataframe) = c(1:nrow(fileDataframe))
    # if(!is.null(modify_columns))
    # {
    #   fileDataframe = modify_columns(fileDataframe)
    # }
    # 
    # #fix misc data for mice
    # ph = as.character(fileDataframe$Phase)
    # if(!is.null(ph)){
    #   ph[grep("foraging", ph)] = "Foraging"
    #   ph[grep("exploration", ph)] = "Exploration"
    #   fileDataframe$Phase = ph
    # }
    # 
    # list_of_dataframes[[i]] = fileDataframe
    fileDataframe = list_of_dataframes[[i]]
    
    #find columns that are common to all files
    if(i == 1){
      common_columns = colnames(fileDataframe)
      meta = 1:ncol(fileDataframe)
    }
    #a column is only in common if all previous files have that column
    namesForThisFile = colnames(fileDataframe)
    common_columns = intersect(namesForThisFile, common_columns)
    
    one_factor_columns = c()
    #for each column, find factor info - 
    #factor levels will be stored in the rv list 
    #so that the pv finder doesn't have to compute them for each measure.
    for(col in 1:length(common_columns)){
      levs = levels(as.factor(fileDataframe[[common_columns[col]]]))
      #if there are more than 10 factors, it's probably numeric not categorical 
      if(length(levs) > 10){
        levs = levs[1]
        numerics = unique(c(numerics, col))
      } else{
        #keep track of all factor levels for this column across all files
        column_factors[[common_columns[col]]] = union(column_factors[[common_columns[col]]], levs)
        
        #if there is exactly one factor in this column, it could be meta data.
        if(length(levs) == 1){
          one_factor_columns = c(one_factor_columns, col)
        }
      }
    }
    
    #only columns that have one factor per file for ALL files are meta data
    meta = intersect(one_factor_columns, meta)
    
    #print(paste("reading file:", i, "/", numfiles))
    cat('.')
  } #end of file loop
  cat('\n')
  
  #TRY TO INFER THE TYPE OF DATA IN COLUMNS BASED ON THEIR FACTORS
  {
    #select only the columns that all files have
    column_factors = column_factors[names(column_factors) %in% common_columns]
    
    #categorical columns have more than two factors (across all files)
    categorical = unlist(lapply(1:length(column_factors), function(i){
      if(length(column_factors[[i]]) > 2){
        return(names(column_factors[i]))
      }
      return(NULL)
    }))
    #categorical columns are not also meta columns, which have one facter (per) file
    categorical = setdiff(categorical, common_columns[meta])
    
    #logical columns have 2 factors (across all files)
    for(col in 1:length(common_columns)){
      levs = column_factors[[common_columns[col]]]
      if(length(levs) == 2){
        bools = c(bools, col)
      }
    }
    #logical columns are not also meta columns, which have one facter (per) file
    bools = setdiff(bools, meta)
  }
  
  
  #LOOK FOR CERTAIN COLUMNS BASED ON THEIR NAMES
  {
    rectime = grep("time", common_columns, ignore.case = TRUE)
    if(length(rectime) > 1){
      rectime = rectime[1]
    }
    rectime = common_columns[rectime]
    
    xcoor = grep("x", common_columns, ignore.case = TRUE)
    ycoor = grep("y", common_columns, ignore.case = TRUE)
    zcoor = grep("z", common_columns, ignore.case = TRUE)
    if(length(xcoor) > 1){
      xcoor = xcoor[1]
    }
    if(length(ycoor) > 1){
      ycoor = ycoor[1]
    }
    if(length(zcoor) > 1){
      zcoor = zcoor[1]
    }
    xcoor = common_columns[xcoor]
    ycoor = common_columns[ycoor]
    zcoor = common_columns[zcoor]
  }
  
  
  #store in rv so that all stages have access to info about column content
  rv$colnames = common_columns
  rv$columnFactors = column_factors
  
  rv$numeric = common_columns[numerics]
  rv$logical = common_columns[bools]
  rv$categorical = categorical
  rv$meta = common_columns[meta]
  
  rv$recordingTime = rectime
  rv$movement = c(xcoor, ycoor)#, zcoor)
  
  #when new files are loaded, automatically populate the UI with the infered column names
  init_automatic_colnames = list()
  init_automatic_colnames$recordingTime = TRUE
  init_automatic_colnames$movement = TRUE
  init_automatic_colnames$logical = TRUE
  init_automatic_colnames$categorical = TRUE
  init_automatic_colnames$meta = TRUE
  init_automatic_colnames$numeric = TRUE
  
  #names(list_of_dataframes) = filenames
  rv$inputdata = list_of_dataframes
  rv$init_automatic_colnames = init_automatic_colnames
  
  class(rv) = "deepFeats_session"
  return(rv)
}

read_deepfeats_files = function(filenames){
  numfiles = length(filenames)
  list_of_dataframes = list()
  
  for(i in 1:numfiles){
    fileDataframe = read.delim(filenames[i], stringsAsFactors = FALSE)
    rownames(fileDataframe) = c(1:nrow(fileDataframe))
    
    #fix misc data for mice
    ph = as.character(fileDataframe$Phase)
    if(!is.null(ph)){
      ph[grep("foraging", ph)] = "Foraging"
      ph[grep("exploration", ph)] = "Exploration"
      fileDataframe$Phase = ph
    }
    
    list_of_dataframes[[i]] = fileDataframe
    
    print(paste("reading file:", i, "/", numfiles))
  }
  
  names(list_of_dataframes) = filenames
  return(list_of_dataframes)
}

print.deepFeats_session = function(session){
  cat("deepFeats session\n")
  study = session$study_name
  if(!is.null(study))
  {
    if(length(study) > 0)
    {
      if(nchar(study) > 0)
      {
        cat(paste("study:", study, "- "))
      }
    }
  }
  cat(paste(session$date, "\n\n"))
  if(is.null(session$inputdata))
  {
    cat("!! missing raw data - re-populate with $inputdata = just_read_files()")
  }
  else
  {
    size = object.size(session$inputdata)
    if(size > 1000000000)
    {
      size_string = paste(round(size / 1000000000), "GB")
    }
    else
    {
      size_string = paste(round(size / 1000000), "MB")
    }
    cat(paste(length(session$inputdata), "raw data frames (", size_string, ")\n"))
    
    filenames = c("", names(session$inputdata)[1:4])
    filenames = paste(filenames, collapse = "\n   ")
    cat(filenames)
    cat("\n\   ...")
  }
  
  cat("\n\nPROGRESS:\n")
  
  if(!is.null(session$sequence_coordinates))
  {
    cat(" * [done] sequence finder\n")
  }else
  {
    cat("   [not finished] sequences finder\n")
  }
  if(!is.null(session$rawPhenovectors))
  {
    cat(" * [done] phenovectors\n")
  }else
  {
    cat("   [not finished] phenovectors\n")
  }
  if(!is.null(session$filteredpv))
  {
    cat(" * [done] phenovector tuning\n")
  }else
  {
    cat("   [not finished] phenovector tuning\n")
  }
  if(!is.null(session$grouped_cluster_data))
  {
    cat(" * [done] clustering\n")
  }else
  {
    cat("   [not finished] clustering\n")
  }
  if(!is.null(session$grouped_cluster_data))
  {
    if(!is.na(session$grouped_cluster_data$modular[1]))
    {
      cat(" * [done] IGP testing\n")
    }else
    {
      cat("   [not finished] IGP testing\n")
    }
  }else
  {
    cat("   [not finished] IGP testing\n")
  }
  
  cat(paste("\n", length(session), "total elements\n"))
}

#loads the server function(s) for each stage
sourceCpp("igp_cpp.cpp")
source("input_stage.R", local = TRUE)
source("exc_finder.R", local = TRUE)
source("phenovectors.R", local = TRUE)
source("pv_tuning.R", local = TRUE)
source("modules.R", local = TRUE)
source("analysis.R", local = TRUE)
#source("quantify.R", local = TRUE)

source("pv_functions.R", local = TRUE)
source("phenovector_supplement.R", local = TRUE)

deepFeats = function(deepFeats_session = NULL)
{
  if(!is.null(deepFeats_session))
  {
    if(class(deepFeats_session) != "deepFeats_session")
    {
      warning("invalid argument - only pass deepFeats_session objects")
      return(deepFeats_session)
    }
    if(is.null(deepFeats_session$inputdata))
    {
      warning("missing raw data - set $inputdata = just_read_files()")
      return(deepFeats_session)
    }
  }
  
  
  library(shiny)
  library(ipc)
  #library(future)
  library(shinyjs)
  library(V8)
  library(psych)
  library(DescTools)
  library(caret)
  library(dynamicTreeCut)
  library(dendextend)
  library(viridis)
  library(clusterRepro)
  library(pheatmap)
  library(RColorBrewer)
  library(parallel)
  library(plot3D)
  library(e1071)
  #library(clusterRepro)
  library(ggplot2)
  library(gridExtra)
  library(qvalue)
  library(DT)
  library(Rcpp)
  library(ggridges)
  library(ggpubr)
  library(corrplot)
  library(Rtsne)
  library(colourpicker)
  
  
  #plan(multiprocess)
  options(shiny.maxRequestSize = 10000 * 1024^2)
  
  
  
  ui = navbarPage(
    title = "DeepFeats",
    id = "stages",
    tabPanel("File input", inputUI),
    tabPanel("Sequence Finder", excUI),
    tabPanel("Phenovectors", pvUI),
    tabPanel("Tuning", tuneUI),
    tabPanel("Modules", modUI),
    tabPanel("Analysis", analysis_ui)
    #tabPanel("Quantify", quantifyUI)
  )
  
  server = function(input, output, session){
    #reactive values that more than one stage needs to access
    rv = reactiveValues(
      blue_button_style = "background-color: DodgerBlue; border-color: DodgerBlue; color: white; width:100%;",
      clustMethod = "ward.D2",
      minClustSize = 1,
      treeCutMethod = "hybrid",
      deepSplit = 4,
      cluster_seed = 131,
      pruned = FALSE,
      modules_found = FALSE
    )
    
    #for some reason, each stage needs it's own version of the save function
    rv$save_app_data = function(rv){
      withProgress(message = "saving...",{
        #reset init_automatic_colnames
        init_automatic_colnames = isolate(rv$init_automatic_colnames)
        for(i in 1:length(init_automatic_colnames))
        {
          init_automatic_colnames[[i]] = TRUE
        }
        rv$init_automatic_colnames = init_automatic_colnames
        #deepFeats_session <<- isolate(reactiveValuesToList(rv))
        
        assign("deepFeats_session", isolate(reactiveValuesToList(rv)), envir = .GlobalEnv)
        
        for(i in 1:10)
        {
          Sys.sleep(0.05)
          incProgress(1/10)
        }
      })
    }
    
    #call each server function - everything will run once,
    #functions that react to reactive values will get registered
    inputServer(input, output, session, rv)
    excServer(input, output, session, rv)
    pvServer(input, output, session, rv)
    tuneServer(input, output, session, rv)
    modServer(input, output, session, rv)
    analysis_server(input, output, session, rv)
    
    #if the user is resuming a previous session, 
    #load the data into the reactive values list
    if(!is.null(deepFeats_session))
    {
      for(i in 1:length(deepFeats_session))
      {
        name = names(deepFeats_session[i])
        rv[[name]] = deepFeats_session[[i]]
        #print(paste("adding", name, "to reactive values"))
      }
      #this should be empty whenever the app is restarted
      rv$measure_select_UI_list = NULL
    }
    
    #modular app design only works if the user closes the browser tab - 
    #pressing 'stop' in Rstudio will crash and fail to return the new data
    session$onSessionEnded(function(){
      stopApp()
    })
  }
  
  runApp(shinyApp(ui, server))
  
  
  deepFeats_session = get("deepFeats_session", envir = .GlobalEnv)
  if(!is.null(deepFeats_session)) class(deepFeats_session) = "deepFeats_session"
  return(deepFeats_session)
  
}


# trim_session = function(session)
# {
#   elements = names(session)
#   elements = setdiff(elements, "inputdata")
#   result = list()
#   for(e in elements)
#   {
#     result[[e]] = data.table::copy(session[[e]])
#   }
#   result
# }

get_clustering_results = function(session)
{
  if(is.null(session$grouped_phenovectors))
  {
    print("no clustering results yet"); return()
  }
  results = list()
  results$phenovectors = session$grouped_phenovectors
  results$temporal_data = session$grouped_temporal_data
  results$meta_data = session$grouped_meta_data
  results$cluster_data = session$grouped_cluster_data
  results$igp_data = session$igpData
  results$centroids = session$centroids
  
  return(results)
}



get_cluster_preview_boxplot_data = function(session, parameters = "")
{
  preview_list = session$cluster_previews_at_thresholds
  parameters = unlist(strsplit(parameters, split = ";"))
  indices = 1:length(preview_list)
  for(param in parameters)
  {
    param_indices = grep(param, names(preview_list))
    indices = intersect(indices, param_indices)
  }
  for(param in indices)
  {
    for(thresh in names(preview_list[[param]]))
    {
      preview_list[[param]][[thresh]] = preview_list[[param]][[thresh]]$cluster_counts
    }
  }
  if(length(indices) == 0)
  {
    print("no preview with that parameter setting")
  }
  else
  {
    param_names = names(preview_list[indices])
    if(length(indices) == 1)
    {
      preview_list = preview_list[[indices]]
    }
    else
    {
      print("multiple matches")
      preview_list = preview_list[indices]
    }
    print(paste("selected: ", param_names))
  }
  return(preview_list)
}


blur = function(x, window)
{
  halfw = floor(window / 2)
  k = seq(from = -halfw, by = 1, to = halfw)
  #a blur kernel with this standard dev mimics smth.gaussian()
  sigma = length(k)/2 / sqrt(pi)
  k = exp(-(k / sigma)^2)
  k = k / sum(k)
  
  result = rep(NA, length(x))
  pad = rep(NA, halfw)
  padded = c(pad, x, pad)
  for(i in (halfw +1):(length(padded) - halfw))
  {
    window = padded[(i-halfw):(i+halfw)]
    conv = sum(window*k)
    result[i-halfw] = conv
  }
  return(result)
}
#applies blur with padding at the begining and end,
#with the option to trim the exess off
padblur = function(x, window, pad = 0, trim = FALSE)
{
  halfw = floor(window / 2)
  k = seq(from = -halfw, by = 1, to = halfw)
  #a blur kernel with this standard dev mimics smth.gaussian()
  sigma = length(k)/2 / sqrt(pi)
  k = exp(-(k / sigma)^2)
  k = k / sum(k)
  
  
  value_pad = rep(pad, halfw * 2)
  bx = c(value_pad, x, value_pad)
  
  result = rep(NA, length(x) + halfw*2)
  for(i in (halfw +1):(length(bx) - halfw))
  {
    window = bx[(i-halfw):(i+halfw)]
    conv = sum(window*k)
    result[i-halfw] = conv
  }
  if(trim)
  {
    result = result[(halfw+1):(halfw + length(x))]
  }
  return(result)
  
}

find_maxes = function(x, indices = TRUE)
{
  maxes = c()
  maxes = rep(FALSE, length(x))
  for(i in 2:(length(x) - 1))
  {
    ismax = x[i] > x[i - 1] & x[i] > x[i + 1]
    if(is.na(ismax)) next
    maxes[i] = ismax
    # if(ismax)
    # {
    #   maxes = c(maxes, i)
    # }
  }
  if(indices)
  {
    maxes = which(maxes)
  }
  return(maxes)
}


add_blur_columns = function(dataframe)
{
  intunnel = as.logical(dataframe$inTunnel)
  intunnel[is.na(intunnel)] = TRUE
  blurs = floor(15*(1.5^(0:10)))
  new_columns = list()
  for(b in 1:length(blurs))
  {
    blr = blurs[b]
    blurred = padblur(vel, window = blr, pad = 0, trim = TRUE)
    blurred = padblur(blurred, window = max(blr/4, 15), pad = 0, trim = TRUE)
    minima = find_maxes(-blurred)
    
    moving = rep(1, length(vel))
    moving[minima] = 0
    moving[blurred == 0] = 0
    moving[intunnel] = 0
    
    moving = list(moving)
    names(moving) = paste('blur_', b, '_', blr, sep = '')
    new_columns = c(new_columns, moving)
  }
  
  new_columns = as.data.frame(new_columns)
  dataframe = cbind(dataframe, new_columns)
  return(dataframe)
}


segment_column = function(col_data, idnum, input)
{
  slider_name = paste('blurWindowSlider', idnum, sep = '')
  
  
  # left = input$viewSlider[1]
  # right = input$viewSlider[2]
  # 
  # col_data = as.numeric(data_frames[[input$viewFile]][[input$columnToSmooth]])
  # if(all(is.na(col_data))) return()
  
  #use_slider_name = 
  window = input[[slider_name]]
  if(is.null(window)) return()
  blurred = padblur(col_data, window = window, pad = 0, trim = TRUE)
  blurred[is.na(blurred)] = 0
  
  
  #######################################
  starts = stops = c()
  start = NA
  for(i in 1:(length(blurred) - 1))
  {
    if(blurred[i] == 0 & blurred[i+1] > 0)
    {
      start = i + 1
      starts = c(starts, start)
    }
    if(blurred[i] > 0 & blurred[i+1] == 0)
    {
      stop = i + 1
      stops = c(stops, stop)
    }
  }
  if(length(starts) > length(stops)) stops = c(stops, length(blurred))
  
  minh_slider_name = paste('minhSlider', idnum, sep = '')
  maxd_slider_name = paste('maxDipSlider', idnum, sep = '')
  
  
  minh = input[[minh_slider_name]]
  maxdip = input[[maxd_slider_name]]
  
  toosmall = c()
  for(s in 1:length(starts))
  {
    strt = starts[s]
    stp = stops[s]
    if(all(blurred[strt:stp] < minh))
    {
      toosmall = c(toosmall, s)
    }
  }
  
  bigstarts = starts[-toosmall]
  bigstops = stops[-toosmall]
  
  
  peaks = find_maxes(blurred)
  troughs = find_maxes(-blurred)
  
  #strt = starts[1]
  #stp = stops[1]
  #starts_notdone = bigstarts[-1]
  #stops_notdone = bigstops
  starts = c()
  stops = c()
  for(s in 1:length(bigstarts))
  {
    starts = c(starts, bigstarts[s])
    troughs_notdone = troughs[troughs > bigstarts[s] & troughs < bigstops[s]]
    for(trf in troughs_notdone)
    {
      # trf = troughs_notdone[1]
      lastpeak = tail(peaks[peaks < trf], 1)
      nextpeak = peaks[peaks > trf][1]
      lastpeak = blurred[lastpeak]
      nextpeak = blurred[nextpeak]
      trfh = blurred[trf]
      
      ar_mean_diff = (lastpeak - trfh + nextpeak - trfh) / 2
      geo_mean_diff = sqrt((lastpeak - trfh) * (nextpeak - trfh))
      avgdiff = (ar_mean_diff + geo_mean_diff) / 2
      
      if(avgdiff > 1 & trfh <= maxdip)
      {
        stops = c(stops, trf - 1)
        starts = c(starts, trf + 1)
      }
    }
    
    stops = c(stops, bigstops[s])
  }
  
  
  toosmall = c()
  for(s in 1:length(starts))
  {
    strt = starts[s]
    stp = stops[s]
    if(all(blurred[strt:stp] < minh))
    {
      toosmall = c(toosmall, s)
    }
  }
  
  if(!is.null(toosmall))
  {
    starts = starts[-toosmall]
    stops = stops[-toosmall]
  }
  
  
  
  
  for(s in 1:length(starts))
  {
    strt = starts[s]
    stp = stops[s]
    
    block = col_data[strt:stp]
    nonzero = which(block > 0)
    
    if(length(nonzero) < 1)
    {
      newstart = newstop = NA
      
      # print(paste(s, ': ', newstart, ', ', newstop))
      # if(length(nonzero) < 1)
      # {
      #   print('a bad thing happend')
      #   print(paste(strt, ':', stp))
      #   print(block)
      # }
      
    } else {
      
      newstart = nonzero[1] + strt - 1
      newstop = tail(nonzero, 1) + strt - 1
    }
    
    
    
    
    
    starts[s] = newstart
    stops[s] = newstop
  }
  
  starts = starts[!is.na(starts)]
  stops = stops[!is.na(stops)]
  
  #print(length(starts))
  #print(length(stops))
  #diffs = stops[2:length(stops)] - starts[1:(length(starts) - 1)]
  
  #print(diffs)
  #print('-------')
  
  #######################################
  #troughs = find_maxes(-blurred)
  
  
  # col_data = col_data[left:right]
  # blurred = blurred[left:right]
  ret = list()
  ret$blurred = blurred
  ret$starts = starts
  ret$stops = stops
  return(ret)
  
}

name_column = function(idnum, input, rv)
{
  
}


smoother_applet = function(data_frames)
{
  ui = fluidPage(
    titlePanel('Smoother'),
    uiOutput(outputId = 'smootherHead'),
    uiOutput(outputId = 'fileplot'),
    uiOutput(outputId = 'smootherBody')
  )
  
  server = function(input, output, session)
  {
    column_names = colnames(data_frames[[1]])
    i=2
    while(i <= length(data_frames))
    {
      column_names = intersect(column_names, colnames(data_frames[[i]]))
      i = i + 1
    }
    
    rv = reactiveValues(column_idnum = 1)
    
    
    session$onSessionEnded(function(){
      stopApp()
    })
    

    
    output$smootherHead = renderUI({
      fluidRow(
        column(
          width = 3,
          selectInput(inputId = 'columnToSmooth', label = 'smooth column:',
                      choices = column_names, width = '100%')
        ),
        column(
          width = 5,
          selectInput(inputId = 'viewFile', label = 'example file:',
                      choices = names(data_frames), width = '100%')
        ),
        column(
          width = 4,
          div(
            style = 'padding-top: 25px;',
            actionButton(inputId = 'applyButton', label = 'save new columns', icon = icon('save'),
                         style = "background-color: DodgerBlue; border-color: DodgerBlue; color: white;")
          )
          
        )
      )
    })
    
    output$fileplot = renderUI({
      fluidRow(
        column(
          width = 1
        ),
        column(
          width = 10,
          fluidRow(
            renderPlot(height = 200, {
              margins = par()$mar #c(bottom, left, top, right)
              margins[1] = 2
              margins[4] = 0
              margins[2] = 0
              par(mar = margins)
              
              col_data = data_frames[[input$viewFile]][[input$columnToSmooth]]
              col_data = as.numeric(col_data)
              if(all(is.na(col_data))) return()
              plot(col_data, type = 'l', lwd = 0.15, xlab = NULL, yaxt = 'n',
                   ylab = input$columnToSmooth, xaxt = 'n', bty = 'n')
              
              left = input$viewSlider[1]
              right = input$viewSlider[2]
              if(is.null(left)) return()
              up = max(col_data, na.rm = TRUE)
              down = min(col_data, na.rm = TRUE)
              color = rgb(red = 0, blue = 1, green = 0, alpha = 0.2)
              
              rect(xleft = left, xright = right, col = color,
                   ybottom = down, ytop = up, border = NA)
            })
          ),
          fluidRow(
            renderUI({
              rows = isolate(nrow(data_frames[[input$viewFile]]))
              
              sliderInput(inputId = 'viewSlider', label = NULL, 
                          min = 0, max = rows, value = c(1, rows), 
                          width = '100%', step = 100)
            })
            
          )
          
        )
      )
    })
    
    output$smootherBody = renderUI({
      ui = rv$added_columns_ui
      
      ui[['add']] = fluidRow(
        column(
          width = 1
        ),
        column(
          width = 3,
          actionButton(inputId = 'addNewColumnButton', label = 'add column')
        )
      )
      
      return(ui)
    })
    
    ##########################################
    ##########################################
    #ADD BUTTON
    ##########################################
    ##########################################
    ##########################################
    observeEvent(input$addNewColumnButton, {
      added_columns_ui = isolate(rv$added_columns_ui)
      idnum = isolate(rv$column_idnum)
      
      
      added_columns_ui[[idnum]] = fluidRow(
        column(
          width = 3,
          fluidRow(
            div(
              style = 'display: inline-block; padding-left: 50px;',
              actionButton(inputId = 'remove', label = NULL, icon = icon('times'))
            ),
            div(
              style = 'display: inline-block; padding-left: 15px;',
              renderUI({
                txt_name = paste('columnName', idnum, sep = '')
                txt = isolate(rv$saved_ui_values[[txt_name]])
                if(is.null(txt)) txt = paste('blurred', input$columnToSmooth, idnum, sep = '_')
                textInput(inputId = txt_name, label = NULL, value = txt, width = '100%')
                #new_colname = name_column(idnum, input, rv)
                
                #h4(paste(input$columnToSmooth, '_blurred_', idnum, sep = ''))
              })
              
            )
            
          ),
          br(),
          fluidRow(
            div(
              style = 'padding-left: 50px;',
              renderUI({
                slider_name = paste('blurWindowSlider', idnum, sep = '')
                val = rv$saved_ui_values[[slider_name]]
                if(is.null(val)) val = 15
                sliderInput(inputId = slider_name, label = 'size of blur widow', 
                              min = 3, max = 1001, step = 2, value = val)
                
                
                
              })
              
            )
            
          ),
          fluidRow(
            div(
              style = 'padding-left: 50px; display: inline-block;',
              renderUI({
                slider_name = paste('minhSlider', idnum, sep = '')
                val = rv$saved_ui_values[[slider_name]]
                if(is.null(val)) val = 1
                maxv = 10
                stepv = maxv / 250
                sliderInput(inputId = slider_name, label = 'min height', 
                            min = 0, max = maxv, step = stepv, value = val, width = 125)
              })
            ),
            div(
              style = 'padding-left: 50px; display: inline-block;',
              renderUI({
                slider_name = paste('maxDipSlider', idnum, sep = '')
                val = rv$saved_ui_values[[slider_name]]
                if(is.null(val)) val = 3
                maxv = 10
                stepv = maxv / 250
                sliderInput(inputId = slider_name, label = 'trough threshold', 
                            min = 0, max = maxv, step = stepv, value = val, width = 125)
              })
            )
          )
          
        ),
        column(
          width = 9,
          renderPlot(height = 200, {
            
            col_data = as.numeric(data_frames[[input$viewFile]][[input$columnToSmooth]])
            if(all(is.na(col_data))) return()
            
            left = input$viewSlider[1]
            right = input$viewSlider[2]
            
            segmented = segment_column(col_data, idnum, input)
            
            
            minh_slider_name = paste('minhSlider', idnum, sep = '')
            maxd_slider_name = paste('maxDipSlider', idnum, sep = '')
            
            minh = input[[minh_slider_name]]
            maxdip = input[[maxd_slider_name]]
            
            col_data = col_data[left:right]
            blurred = segmented$blurred[left:right]
            starts = segmented$starts
            stops = segmented$stops
            
            
            margins = par()$mar #c(bottom, left, top, right)
            margins[1] = 2
            margins[4] = 0
            margins[2] = 0
            par(mar = margins)
            
            plot(x = left:right, col_data, type = 'l', lwd = 0.15, xlab = NULL, yaxt = 'n',
                 ylab = input$columnToSmooth, xaxt = 'n', bty = 'n')
            
            up = max(col_data, na.rm = TRUE)
            down = min(col_data, na.rm = TRUE)
            color = rgb(red = 0, blue = 1, green = 0, alpha = 0.2)
            rect(xleft = starts, xright = stops, ytop = up, ybottom = down,
                 col = color, border = NA)
            
            #abline(v = troughs, col = 'red')
            lines(x = left:right, y = blurred)
            abline(h = minh, lty = 'dotted')
            abline(h = maxdip, lty = 'dotted')
          })
        )
      )
      
      rv$column_idnum = idnum + 1
      rv$added_columns_ui = added_columns_ui
      
    })
    
    ##########################################
    ##########################################
    #DYNAMIC BUTTON LISTENER
    ##########################################
    ##########################################
    ##########################################
    observeEvent(reactiveValuesToList(input), {
      
      added_columns_ui = isolate(rv$added_columns_ui)
      if(is.null(added_columns_ui)) return()
      
      saved_ui_values = list()
      
      max_idnum = isolate(rv$column_idnum)
      if(length(max_idnum) == 0) return()
      for(idnum in 1:max_idnum)
      {
        slider_name = paste('blurWindowSlider', idnum, sep = '')
        slider_val = input[[slider_name]]
        
        min_slider_name = paste('minhSlider', idnum, sep = '')
        maxdip_slider_name = paste('maxDipSlider', idnum, sep = '')
        
        min_slider_val = input[[min_slider_name]]
        maxdip_slider_val = input[[maxdip_slider_name]]
        
        txt_name = paste('columnName', idnum, sep = '')
        txt_val = input[[txt_name]]
        
        if(is.null(slider_val)) next
        if(is.null(min_slider_val)) next
        if(is.null(maxdip_slider_val)) next
        
        saved_ui_values[[slider_name]] = slider_val
        saved_ui_values[[min_slider_name]] = min_slider_val
        saved_ui_values[[maxdip_slider_name]] = maxdip_slider_val
        saved_ui_values[[txt_name]] = txt_val
      }
      
      rv$saved_ui_values = saved_ui_values
    })
    
    
    ##########################################
    ##########################################
    #save new columns
    ##########################################
    ##########################################
    observeEvent(input$applyButton, {
      max_idnum = isolate(rv$column_idnum)
      nfiles = length(data_frames)
      disable('applyButton')
      withProgress(value = 0, message = 'adding new columns', {
        for(f in 1:nfiles)
        {
          df = data_frames[[f]]
          newcols = list()
          for(idnum in 1:max_idnum)
          {
            slider_name = paste('blurWindowSlider', idnum, sep = '')
            slider_val = rv$saved_ui_values[[slider_name]]
            
            if(is.null(slider_val)) next;
            
            txt_name = paste('columnName', idnum, sep = '')
            txt = isolate(rv$saved_ui_values[[txt_name]])
            
            
            
            col_data = as.numeric(df[[input$columnToSmooth]])
            
            segmented = segment_column(col_data, idnum, input)
            
            starts = segmented$starts
            stops = segmented$stops
            new_coldata = rep(0, length(col_data))
            for(s in 1:length(starts))
            {
              strt = starts[s]
              stp = stops[s]
              new_coldata[strt:stp] = 1
            }
            
            newcols[[txt]] = new_coldata
          }
          
          newcols = as.data.frame(newcols)
          df = cbind(df, newcols)
          
          data_frames[[f]] = df
          
          incProgress(amount = 1/nfiles, detail = paste('file', f, '/', nfiles))
        }
      })
      
      assign("data_frames", data_frames, envir = .GlobalEnv)
      enable('applyButton')
    })
  }
  
  

  
  
  runApp(shinyApp(ui, server))
  
  data_frames = get("data_frames", envir = .GlobalEnv)
  return(data_frames)
}
