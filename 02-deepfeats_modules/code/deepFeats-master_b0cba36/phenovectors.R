pvUI = fluidPage(
  titlePanel("Phenovectors"),
  uiOutput("pvBody")
)

#takes a data frame for a single excursion and extracts the original foraging measures.
#returns a named vector
deepfeats_foraging_features = function(excursionRaw){
  if (excursionRaw$Phase[1] == "Exploration"){
    phaseNum = 1
  }else{
    phaseNum = 2
  }
  
  startTime = excursionRaw$RecordingTime[1]
  
  #position information
  
  xposCentered = excursionRaw$Xc
  yposCentered = excursionRaw$Yc
  
  xstat = suppressWarnings(describe(xposCentered))[-c(1,2)] #remove 'vars' and 'n'
  ystat = suppressWarnings(describe(yposCentered))[-c(1,2)]
  # xstat$entropy <- suppressWarnings(Entropy(xposCentered))
  # ystat$entropy <- suppressWarnings(Entropy(yposCentered))
  xstat$entropy <- suppressWarnings(empirical_entropy(xposCentered))
  ystat$entropy <- suppressWarnings(empirical_entropy(yposCentered))
  xstat[is.na(xstat)] <- 0
  ystat[is.na(ystat)] <- 0
  
  DV = captureDistanceVelocity(exTable = excursionRaw)
  DV[is.na(DV)] = 0 #added june 18
  
  GB = gearBouts(exTable = excursionRaw)
  ZT = zoneTracker(exTable = excursionRaw)
  
  posv = as.numeric(c(length(xposCentered), xstat, ystat, DV, GB, ZT, startTime, phaseNum))
  
  posvNames = c("length",
                paste("x", names(xstat), sep = "."),
                paste("y", names(ystat), sep = "."),
                names(DV), names(GB), names(ZT), "start.time", "phase")
  
  names(posv) = posvNames
  return(posv)
}

extract_custom_feature = function(excursionRaw, measure, column, rv){
  fun = switch (measure,
                "mean" = measureMean,
                "median" = measureMedian,
                "min" = measureMin,
                "max" = measureMax,
                "range" = measureRange,
                "std.dev" = measureSd,
                "trimed.mean" = measureTrimedMean,
                "mad" = measureMad,
                "skew" = measureSkew,
                "kurtosis" = measureKurt,
                "std.error" = measureStdError,
                "entropy" = measureEntropy,
                "n" = measureN,
                "sum" = measureSum,
                "percent.true" = percentTrue,
                "count.visits" = countVisits,
                "count.trans" = countTrans,
                "avg.run.length" = avgRunLength,
                "min.run.length" = minRunLength,
                "max.run.length" = maxRunLength
  )
  
  inputvect = excursionRaw[,column]
  inputvect = inputvect[!is.na(inputvect)]
  
  #use rv to pass multiple arguments to each function
  #which they may or may not use
  levs = rv$columnFactors[[column]]
  rv$levs = levs
  
  #catch errors in cases where a function cannot be applied to the given input,
  #or any other misc errors
  measurement = try(suppressWarnings(fun(inputvect, rv)))
  
  if(inherits(measurement, "try-error")){
    err = paste("'", measure, "' cannot be applied to '", column, "'", sep = "")
    errors = c(errors, err)
  } else {
    len = length(measurement)
    measurement = as.numeric(measurement)
    #attemp to name factors "true" or "false"
    # if(len == 2){
    #   levs = as.logical(as.numeric())
    # }
    
    
    measurement[is.na(measurement) | is.infinite(measurement)] = 0
    
    #if there are multiple return values, the measure was applied to a categorical column.
    #loop through each component and create a named phenovector component for each level
    if(len > 1)
    {
      measure_names = c()
      for(i in 1:length(measurement))
      {
        level = levs[i]
        name = paste(measure, "(", column, ":", level, ")", sep = "")
        measure_names = c(measure_names, name)
      }
    }
    else
    {
      measure_names = paste(measure, "(", column, ")", sep = "")
    }
    
    
  }
  names(measurement) = measure_names
  return(measurement)
}

discard_error_columns = function(rawPhenovectors, phenovector){
  if(!is.null(rawPhenovectors)){
    #if a measure failed for one phenovector, it should fail for all,
    #(a measure should only fail if it does not make sense)
    #so remove the entire phenovectors column by that name 
    common = names(phenovector) %in% colnames(rawPhenovectors)
    if(length(common) < ncol(rawPhenovectors)){
      #only subset phenovectors when there are fewer columns in the current row
      #than in the total matrix. if there are more, then let rbind work as usual
      rawPhenovectors = rawPhenovectors[,common]
    }
  }
  return(rawPhenovectors)
}

build_phenovectors = function(input, rv){
  
  list_of_dataframes = rv$inputdata
  sequence_coords = rv$sequence_coordinates
  measureList = rv$custom_measures
  errors = c()
  
  use_landmarks = as.numeric(input$landmarkSetsForPV)
  
  sequence_coords = sequence_coords[sequence_coords$landmarkSet %in% use_landmarks,]
  
  # sequence_list = rv$sequence_list
  # sequence_counts = rv$sequence_counts
  # saved_landmark_values = rv$saved_landmark_inputs
  # 
  # 
  # sets = names(sequence_list)
  # setnames = rep(NA, length(sets))
  # set_counts = rep(NA, length(sets))
  # for(s in 1:length(sets))
  # {
  #   from_col_id = paste('landmarkColumnFrom', sets[s], sep = '')
  #   to_col_id = paste('landmarkColumnTo', sets[s], sep = '')
  #   from_col = saved_landmark_values[[from_col_id]]
  #   to_col = saved_landmark_values[[to_col_id]]
  #   
  #   setname = paste('set ', s, ' (', from_col, '->', to_col, ')', sep = '')
  #   setnames[s] = setname
  #   set_counts[s] = sum(sequence_counts[[s]]$total)
  # }
  # 
  # sets = sets[use_landmarks]
  # setnames = setnames[use_landmarks]
  # set_counts = set_counts[use_landmarks]
  # total_seqs = sum(set_counts)
  # 
  # print(sets)
  # print(setnames)
  # print(set_counts)
  # print(total_seqs)
  # 
  # sequence_list = rv$sequence_list
  # sequence_counts = rv$sequence_counts
  # use_landmarks = as.character(input$landmarkSetsForPV)
  # sequence_list = sequence_list[use_landmarks]
  # sequence_counts = sequence_counts[use_landmarks]
  
  temporalData = NULL
  metaData = NULL
  rawPhenovectors = NULL
  
  allCimars = c()
  
  
  
  withProgress(message = "building phenovectors", value = 0, {
    num_sequences = nrow(sequence_coords)
    # for(set in 1:length(sets))
    # {
    #   set_sequences = sequence_list[[set]]
    #   for(file in 1:length(set_sequences))
    #   {
    #     sequence_coords = set_sequences[[file]]
    #     num_sequences = nrow(sequence_coords)
    #   }
    # }
    for(s in 1:num_sequences)
    {
      # file = sequence_coords[s,1]
      # seq = sequence_coords[s,2]
      # start = sequence_coords[s,3]
      # end = sequence_coords[s,4]
      file = sequence_coords$file[s]
      seq = sequence_coords$seq[s]
      start = sequence_coords$start[s]
      end = sequence_coords$stop[s]
      
      file_dataframe = list_of_dataframes[[file]]
      sequence_raw_data = file_dataframe[start:end,]
      
      #center position data relative to sequence start if enabled
      if(input$center){
        mcols = rv$movement #all columns that are marked 'position tracking' in the UI
        for(i in 1:length(mcols)){
          sequence_raw_data[,mcols[i]] = as.numeric(sequence_raw_data[,mcols[i]]) - 
            as.numeric(sequence_raw_data[1,mcols[i]])
        }
      }
      
      phenovector = c()
      ####################################
      #apply default phenovector measures if selected
      ####################################
      if(length(rv$default_features_included) > 0)
      {
        phenovector = deepfeats_foraging_features(sequence_raw_data)
        phenovector = phenovector[names(phenovector) %in% rv$default_features_included]
      }
      
      #if there are additional custom measures
      if(length(measureList) > 0){
        for(m in 1:length(measureList)){
          
          measure = measureList[[m]][1]
          column = measureList[[m]][2]
          
          custom_measures = extract_custom_feature(sequence_raw_data, measure, column, rv)
          phenovector = c(phenovector, custom_measures)
        }
      }
      
      ####### collect temporal info
      ################################################################################
      #TODO generalize for unknown columns
      startTime = sequence_raw_data$RecordingTime[1]
      endTime = sequence_raw_data$RecordingTime[nrow(sequence_raw_data)]
      duration = endTime - startTime
      phase = sequence_raw_data$Phase[1]
      
      {
        #get previous exc coords
        prev_seq = s - 1
        if(prev_seq == 0)
        {
          front_interim = startTime# file_dataframe$RecordingTime[start]
        }
        else
        {
          prev_coords = sequence_coords[prev_seq,]
          prev_file = prev_coords[1]
          if(prev_file == file)
          {
            prev_end_row = as.vector(as.matrix(prev_coords[4]))
            prev_end_time = file_dataframe$RecordingTime[prev_end_row]
            front_interim = startTime - prev_end_time
          }
          else
          {
            #print(paste("not same file for start: prev", prev_file, file))
            front_interim = startTime# file_dataframe$RecordingTime[start]
          }
        }
        #get next exc coords
        next_seq = s + 1
        if(next_seq > nrow(sequence_coords))
        {
          tail_interim = file_dataframe$RecordingTime[nrow(file_dataframe)] - endTime
          #file_dataframe$RecordingTime[endTime]
        }
        else
        {
          next_coords = sequence_coords[next_seq,]
          next_file = next_coords[1]
          if(next_file == file)
          {
            next_start_row = as.vector(as.matrix(next_coords[3]))
            next_start_time = file_dataframe$RecordingTime[next_start_row]
            tail_interim = next_start_time - endTime
          }
          else
          {
            #print(paste("not same file for end", file, "next", next_file))
            tail_interim = file_dataframe$RecordingTime[nrow(file_dataframe)] - endTime
            #file_dataframe$RecordingTime[endTime]
          }
        }
        
      }
      
      
      temp = c("startRow" = start, "endRow" = end, "startTime" = startTime, 
               "endTime" = endTime, "duration" = duration, "order" = seq, "phase" = phase, "file" = file,
               "pause.before" = front_interim, "pause.after" = tail_interim)
      temporalData = rbind(temporalData, temp)
      
      if("pause.before" %in% rv$default_features_included)
      {
        new_names = c(names(phenovector), "pause.before")
        phenovector = c(phenovector, front_interim)
        names(phenovector) = new_names
      }
      if("pause.after" %in% rv$default_features_included)
      {
        new_names = c(names(phenovector), "pause.after")
        phenovector = c(phenovector, tail_interim)
        names(phenovector) = new_names
      }
      
      ####### collect meta data
      ################################################################################
      meta = c()
      for(metaCol in 1:length(rv$meta))
      {
        meta_colname = rv$meta[metaCol]
        value = sequence_raw_data[1,meta_colname] #only the first value matters for meta data by definition
        names(value) = meta_colname
        meta = c(meta, value)
      }
      metaData = rbind(metaData, meta)
      ################################################################################
      
      #as the phenovector matrix is built, only keep columns for measurements 
      #that could be applied successfully for all excursions
      rawPhenovectors = discard_error_columns(rawPhenovectors, phenovector)
      #add new phenovector to the data frame
      rawPhenovectors = rbind(rawPhenovectors, phenovector)
      
      #print(paste("sequence", s, "/", nrow(sequence_coords)))
      if(s %% 25 == 0 | s == num_sequences){
        incProgress(25/num_sequences, detail = paste(s, "/", num_sequences))
      }
    }
  })
  
  
  if(nrow(rawPhenovectors) < 2)
  {
    print("less than two phenovectors")
    return()
  }
  
  #JUNE 18 change
  ###############
  # bad_rows = rep(FALSE, nrow(rawPhenovectors))
  # for(r in 1:nrow(rawPhenovectors))
  # {
  #   row = as.vector(as.matrix(scaled_phenovectors[r,]))
  #   bad_rows[r] = any(is.na(row)) | any(is.infinite(row))
  # }
  # rownames(rawPhenovectors) = rownames(sequence_coords)
  # print("rows of raw phenovectors")
  # print(nrow(rawPhenovectors))
  # print("rows after na removal")
  # narm = na.omit(rawPhenovectors)
  # print(nrow(narm))
  # print("diff:")
  # print(nrow(rawPhenovectors) - nrow(narm))
  # missing = which(!(rownames(rawPhenovectors) %in% rownames(narm)))
  # print(missing)
  # seq = sequence_coords
  # raw = rawPhenovectors
  # rownames(seq) = paste(1:nrow(seq), rownames(seq))
  # rownames(raw) = 1:nrow(raw)
  # print(seq[missing,])
  # print(raw[missing,])
  #print(which(!(rownames(rawPhenovectors) %in% rownames(narm))))
  ###############
  
  #TODO change na removal
  #normalize by column
  colNormPhenovectors = scale(rawPhenovectors)
  colNormPhenovectors = t(na.omit(t(colNormPhenovectors)))
  #scaling can result in NAs if a column has only one unique value
  
  #normalize by row
  if(ncol(rawPhenovectors) > 1){ #can't divide by std.dv of zero
    rowNormPhenovectors = t(scale(t(rawPhenovectors)))
  } else {
    rowNormPhenovectors = rawPhenovectors
  }
  
  #entire cols can become na if they have the same value,
  #na.omit will omit all rows, and hclust will have no input
  #temporary - don't remove na's, see above
  #pvnorm[is.na(pvnorm)] = 0
  #colNormPhenovectors[is.na(colNormPhenovectors)] = 0
  
  
  rownames(colNormPhenovectors) = rownames(sequence_coords)
  rownames(rowNormPhenovectors) = rownames(sequence_coords)
  rownames(rawPhenovectors) = rownames(sequence_coords)
  rownames(temporalData) = rownames(sequence_coords)
  rownames(metaData) = rownames(sequence_coords)
  
  temporalData = as.data.frame(temporalData, stringsAsFactors = FALSE)
  metaData = as.data.frame(metaData, stringsAsFactors = FALSE)
  
  #rawPhenovectors is a data frame w named rows and cols
  rv$rawPhenovectors = rawPhenovectors
  rv$rowNormPhenovectors = rowNormPhenovectors
  rv$colNormPhenovectors = colNormPhenovectors
  rv$temporalData = temporalData
  rv$metaData = metaData
  rv$rows_after_trimming_badVals = 1:nrow(rawPhenovectors) #keep all rows by defualt, the next stage may omit NAs
  
  #pvrv$errors = unique(errors)
  rv$pvFound = TRUE
}

build_phenovectors2 = function(input, rv){
  
  list_of_dataframes = rv$inputdata
  sequence_coords = rv$sequence_coordinates
  measureList = rv$custom_measures
  errors = c()
  
  temporalData = NULL
  metaData = NULL
  rawPhenovectors = NULL

  allCimars = c()
  
  withProgress(message = "building phenovectors", value = 0, {
    num_sequences = nrow(sequence_coords)
    for(s in 1:num_sequences)
    {
      file = sequence_coords[s,1]
      seq = sequence_coords[s,2]
      start = sequence_coords[s,3]
      end = sequence_coords[s,4]
      
      file_dataframe = list_of_dataframes[[file]]
      sequence_raw_data = file_dataframe[start:end,]
      
      #center position data relative to sequence start if enabled
      if(input$center){
        mcols = rv$movement #all columns that are marked 'position tracking' in the UI
        for(i in 1:length(mcols)){
          sequence_raw_data[,mcols[i]] = as.numeric(sequence_raw_data[,mcols[i]]) - 
            as.numeric(sequence_raw_data[1,mcols[i]])
        }
      }
      
      phenovector = c()
      ####################################
      #apply default phenovector measures if selected
      ####################################
      if(length(rv$default_features_included) > 0)
      {
        phenovector = deepfeats_foraging_features(sequence_raw_data)
        phenovector = phenovector[names(phenovector) %in% rv$default_features_included]
      }
      
      #if there are additional custom measures
      if(length(measureList) > 0){
        for(m in 1:length(measureList)){
          
          measure = measureList[[m]][1]
          column = measureList[[m]][2]
          
          custom_measures = extract_custom_feature(sequence_raw_data, measure, column, rv)
          phenovector = c(phenovector, custom_measures)
        }
      }
      
      ####### collect temporal info
      ################################################################################
      #TODO generalize for unknown columns
      startTime = sequence_raw_data$RecordingTime[1]
      endTime = sequence_raw_data$RecordingTime[nrow(sequence_raw_data)]
      duration = endTime - startTime
      phase = sequence_raw_data$Phase[1]
      
      {
        #get previous exc coords
        prev_seq = s - 1
        if(prev_seq == 0)
        {
          front_interim = startTime# file_dataframe$RecordingTime[start]
        }
        else
        {
          prev_coords = sequence_coords[prev_seq,]
          prev_file = prev_coords[1]
          if(prev_file == file)
          {
            prev_end_row = as.vector(as.matrix(prev_coords[4]))
            prev_end_time = file_dataframe$RecordingTime[prev_end_row]
            front_interim = startTime - prev_end_time
          }
          else
          {
            #print(paste("not same file for start: prev", prev_file, file))
            front_interim = startTime# file_dataframe$RecordingTime[start]
          }
        }
        #get next exc coords
        next_seq = s + 1
        if(next_seq > nrow(sequence_coords))
        {
          tail_interim = file_dataframe$RecordingTime[nrow(file_dataframe)] - endTime
            #file_dataframe$RecordingTime[endTime]
        }
        else
        {
          next_coords = sequence_coords[next_seq,]
          next_file = next_coords[1]
          if(next_file == file)
          {
            next_start_row = as.vector(as.matrix(next_coords[3]))
            next_start_time = file_dataframe$RecordingTime[next_start_row]
            tail_interim = next_start_time - endTime
          }
          else
          {
            #print(paste("not same file for end", file, "next", next_file))
            tail_interim = file_dataframe$RecordingTime[nrow(file_dataframe)] - endTime
              #file_dataframe$RecordingTime[endTime]
          }
        }
        
      }
      
      
      temp = c("startRow" = start, "endRow" = end, "startTime" = startTime, 
               "endTime" = endTime, "duration" = duration, "order" = seq, "phase" = phase, "file" = file,
               "pause.before" = front_interim, "pause.after" = tail_interim)
      temporalData = rbind(temporalData, temp)
      
      if("pause.before" %in% rv$default_features_included)
      {
        new_names = c(names(phenovector), "pause.before")
        phenovector = c(phenovector, front_interim)
        names(phenovector) = new_names
      }
      if("pause.after" %in% rv$default_features_included)
      {
        new_names = c(names(phenovector), "pause.after")
        phenovector = c(phenovector, tail_interim)
        names(phenovector) = new_names
      }
      
      ####### collect meta data
      ################################################################################
      meta = c()
      for(metaCol in 1:length(rv$meta))
      {
        meta_colname = rv$meta[metaCol]
        value = sequence_raw_data[1,meta_colname] #only the first value matters for meta data by definition
        names(value) = meta_colname
        meta = c(meta, value)
      }
      metaData = rbind(metaData, meta)
      ################################################################################
      
      #as the phenovector matrix is built, only keep columns for measurements 
      #that could be applied successfully for all excursions
      rawPhenovectors = discard_error_columns(rawPhenovectors, phenovector)
      #add new phenovector to the data frame
      rawPhenovectors = rbind(rawPhenovectors, phenovector)
      
      #print(paste("sequence", s, "/", nrow(sequence_coords)))
      if(s %% 25 == 0 | s == num_sequences){
        incProgress(25/num_sequences, detail = paste(s, "/", num_sequences))
      }
    }
  })
  
  
  if(nrow(rawPhenovectors) < 2)
  {
    print("less than two phenovectors")
    return()
  }
  
  #JUNE 18 change
  ###############
  # bad_rows = rep(FALSE, nrow(rawPhenovectors))
  # for(r in 1:nrow(rawPhenovectors))
  # {
  #   row = as.vector(as.matrix(scaled_phenovectors[r,]))
  #   bad_rows[r] = any(is.na(row)) | any(is.infinite(row))
  # }
  # rownames(rawPhenovectors) = rownames(sequence_coords)
  # print("rows of raw phenovectors")
  # print(nrow(rawPhenovectors))
  # print("rows after na removal")
  # narm = na.omit(rawPhenovectors)
  # print(nrow(narm))
  # print("diff:")
  # print(nrow(rawPhenovectors) - nrow(narm))
  # missing = which(!(rownames(rawPhenovectors) %in% rownames(narm)))
  # print(missing)
  # seq = sequence_coords
  # raw = rawPhenovectors
  # rownames(seq) = paste(1:nrow(seq), rownames(seq))
  # rownames(raw) = 1:nrow(raw)
  # print(seq[missing,])
  # print(raw[missing,])
  #print(which(!(rownames(rawPhenovectors) %in% rownames(narm))))
  ###############
    
  #TODO change na removal
  #normalize by column
  colNormPhenovectors = scale(rawPhenovectors)
  colNormPhenovectors = t(na.omit(t(colNormPhenovectors)))
  #scaling can result in NAs if a column has only one unique value
  
  #normalize by row
  if(ncol(rawPhenovectors) > 1){ #can't divide by std.dv of zero
    rowNormPhenovectors = t(scale(t(rawPhenovectors)))
  } else {
    rowNormPhenovectors = rawPhenovectors
  }
  
  #entire cols can become na if they have the same value,
  #na.omit will omit all rows, and hclust will have no input
  #temporary - don't remove na's, see above
  #pvnorm[is.na(pvnorm)] = 0
  #colNormPhenovectors[is.na(colNormPhenovectors)] = 0
  

  rownames(colNormPhenovectors) = rownames(sequence_coords)
  rownames(rowNormPhenovectors) = rownames(sequence_coords)
  rownames(rawPhenovectors) = rownames(sequence_coords)
  rownames(temporalData) = rownames(sequence_coords)
  rownames(metaData) = rownames(sequence_coords)
  
  temporalData = as.data.frame(temporalData, stringsAsFactors = FALSE)
  metaData = as.data.frame(metaData, stringsAsFactors = FALSE)
 
  #rawPhenovectors is a data frame w named rows and cols
  rv$rawPhenovectors = rawPhenovectors
  rv$rowNormPhenovectors = rowNormPhenovectors
  rv$colNormPhenovectors = colNormPhenovectors
  rv$temporalData = temporalData
  rv$metaData = metaData
  rv$rows_after_trimming_badVals = 1:nrow(rawPhenovectors) #keep all rows by defualt, the next stage may omit NAs
  
  #pvrv$errors = unique(errors)
  rv$pvFound = TRUE
}

all_feature_names = function(input, rv, pvrv){
  
  
  all_features = rv$default_features_included
  
  custom_measures = rv$custom_measures
  for(measure in custom_measures)
  {
    operation = measure[1]
    column = measure[2]
    column_factors = rv$columnFactors[[column]]
    
    if(operation %in% pvrv$ops[["multi cat"]] & length(column_factors) > 1)
    {
      for(factor in column_factors)
      {
        feature = paste(operation, "(", column, ":", factor, ")", sep = "")
        all_features = c(all_features, feature)
      }
    }
    else
    {
      feature = paste(operation, "(", column, ")", sep = "")
      all_features = c(all_features, feature)
    }
  }
  
  return(all_features)
}

#when the app is started, rebuild the entire 'measure_select_UI_list' list in rv
#using saved 'measure_selectInput_values'. This should ensure that old 
#UI elements are not reused, because they won't react properly to saved values.
build_measure_select_UI_from_saved = function(input, rv, pvrv){
  #print('calling the big function')
  
  saved_measures = isolate(rv$measure_selectInput_values)
  max_idnum = isolate(rv$custom_measure_input_idnum)
  # print(paste('max id is', max_idnum))
  # print('saved measures')
  # print(saved_measures)
  if(length(max_idnum) == 0) return()
  
  for(id in 1:max_idnum)
  {
    operation_select_id = paste("operations", id, sep = "")
    column_select_id = paste("columns", id, sep = "")
    operations = saved_measures[[operation_select_id]]
    columns = saved_measures[[column_select_id]]
    
    if(is.null(operations) | is.null(columns)) next
    

    local({
      idnum = id
      rv$measure_select_UI_list[[as.character(idnum)]] = fluidRow(
        column(
          width = 2,
          {
            remove_button_id = paste("remove", idnum, sep = "")
            actionButton(inputId = remove_button_id, label = "remove", style = "position:relative; top: 25px")
          }
        ),
        column(
          width = 5,
          renderUI({
            ops = list()
            ops[["stats"]] = c("mean", "median", "min", "max", "range", "std.dev", "trimed.mean", "mad",
                               "skew", "kurtosis", "std.error", "entropy", "n", "sum", "mode")
            
            ops[["single cat"]] = c("count.trans")
            ops[["multi cat"]] = c("percent.true", "count.visits", 
                                   "avg.run.length", "min.run.length", "max.run.length")
            pvrv$ops = ops
            #single vs multi is a distinction that only exists under the hood
            #to tell the UI how to generate the text displayed for the phenovector.
            #combine choices for select input
            ch = list()
            ch[["stats"]] = ops[["stats"]]
            ch[["logical / categorical"]] = unlist(c(ops[["single cat"]], ops[["multi cat"]]))
            
            operation_input_id = paste("operations", idnum, sep = "")
            #print(paste('operation was', rv$measure_selectInput_values[[operation_input_id]]))
            selectInput(inputId = operation_input_id, label = "operation(s)",
                        choices = ch, multiple = TRUE, width = '100%', 
                        selected = saved_measures[[operation_input_id]])
          })
        ),
        column(
          width = 5,
          renderUI({
            cols = list()
            cols[["numeric"]] = rv$numeric
            cols[["logical / categorical"]] = c(rv$categorical, rv$logical)
            cols[["meta-data"]] = rv$meta
            
            column_select_id = paste("columns", idnum, sep = "")
            selectInput(inputId = column_select_id, label = "column(s)", 
                        choices = cols, multiple = TRUE, width = '100%', 
                        selected = saved_measures[[column_select_id]])
          })
          
        )
      )
    })
    
    
  }#end for
  
}

pvServer = function(input, output, session, rv){
  
  pvrv = reactiveValues(
    ops = NULL
  )
  
  #REACT TO REMOVE BUTTON(S) AND MEASURE SELECTION INPUTS 
  #since there are multiple dynamically generated input channels with unknown names to respond to,
  #we have to react to all input changes and check for the channels of interest programmatically
  observeEvent(reactiveValuesToList(input), {
    
    ui_list = isolate(rv$measure_select_UI_list)
    if(is.null(ui_list)) return()
    #build measure list
    custom_measures = list()
    listindex = 1
    idnum = 1
    saved_input_values = list()
    
    max_idnum = isolate(rv$custom_measure_input_idnum)
    if(length(max_idnum) == 0) return()
    
    
    #print('reacting to selection')
    
    #loop through all the possible remove buttons
    remove_button_name = paste("remove", idnum, sep = "")
    #print(paste(remove_button_name, 'was', input[[remove_button_name]]))
    #while(idnum <= max_idnum | !is.null(input[[remove_button_name]]))
    for(idnum in 1:max_idnum)
    {
      operation_select_id = paste("operations", idnum, sep = "")
      column_select_id = paste("columns", idnum, sep = "")
      operations = input[[operation_select_id]]
      columns = input[[column_select_id]]
      
      #print(paste('inside loop: op', operation_select_id, 'was', operations))
      
      #if a remove button was pressed (value > 0) 
      #then remove the fluidRow corresponding to that button
      remove_button_name = paste("remove", idnum, sep = "")
      button_value = input[[remove_button_name]]
      if(is.null(button_value)) next
      
      if(button_value > 0)
      {
        rv$measure_select_UI_list[[as.character(idnum)]] = NULL
        #also remove the measures from the list that tracks the selectInputs
        saved_input_values[[operation_select_id]] = NULL
        saved_input_values[[column_select_id]] = NULL
      }
      #otherwise check the inputs for this fluidRow and update the list of measures
      else
      {
        #add the measures to the list in the form c(operation, column operand)
        for(op in operations)
        {
          for(col in columns)
          {
            custom_measures[[listindex]] = c(op, col)
            listindex = listindex + 1
          }
        }
        #also add the input values to rv so that the user can reload the app with them
        if(!is.null(operations) & !is.null(columns))
        {
          #print('saving operations')
          saved_input_values[[operation_select_id]] = operations
          saved_input_values[[column_select_id]] = columns
        }
        
      }
      
      # idnum = idnum + 1
      # remove_button_name = paste("remove", idnum, sep = "")
    }
    
    # print('saving input values')
    # print(saved_input_values)
    rv$measure_selectInput_values = saved_input_values
    rv$custom_measures = custom_measures
    
  })
  
  #CREATE TEXT FOR DISPLAYING PHENOVECTOR COMPONENTS
  observe({
    input$useDefault
    rv$custom_measures
    rv$all_feature_names = all_feature_names(input, rv, pvrv)
  })
  
  #ADD A NEW SET OF INPUTS 
  #this function creates four UI elements ('remove' button, operation selection, column selection, and line break)
  #and appends them to the 'selectUIlist' list to be displayed.
  observeEvent(input$addbutton, {
    #selectList = pvrv$selectUIlist

    #increment the idnum so that all sets of controls have unique names
    selectUI = list()
    idnum = isolate(rv$custom_measure_input_idnum) + 1
    if(length(idnum) == 0) idnum = 1 #in case this is the first custom measure added
    rv$custom_measure_input_idnum = idnum
    
    rv$measure_select_UI_list[[as.character(idnum)]] = fluidRow(
      column(
        width = 2,
        {
          remove_button_id = paste("remove", idnum, sep = "")
          actionButton(inputId = remove_button_id, label = "remove", style = "position:relative; top: 25px")
        }
      ),
      column(
        width = 5,
        renderUI({
          ops = list()
          ops[["stats"]] = c("mean", "median", "min", "max", "range", "std.dev", "trimed.mean", "mad",
                             "skew", "kurtosis", "std.error", "entropy", "n", "sum", "mode")
          
          ops[["single cat"]] = c("count.trans")
          ops[["multi cat"]] = c("percent.true", "count.visits", 
                                 "avg.run.length", "min.run.length", "max.run.length")
          pvrv$ops = ops
          #single vs multi is a distinction that only exists under the hood
          #to tell the UI how to generate the text displayed for the phenovector.
          #combine choices for select input
          ch = list()
          ch[["stats"]] = ops[["stats"]]
          ch[["logical / categorical"]] = unlist(c(ops[["single cat"]], ops[["multi cat"]]))
          
          operation_input_id = paste("operations", idnum, sep = "")
          #print(paste('operation was', rv$measure_selectInput_values[[operation_input_id]]))
          selectInput(inputId = operation_input_id, label = "operation(s)",
                      choices = ch, multiple = TRUE, width = '100%', 
                      selected = rv$measure_selectInput_values[[operation_input_id]])
        })
      ),
      column(
        width = 5,
        renderUI({
          cols = list()
          cols[["numeric"]] = rv$numeric
          cols[["logical / categorical"]] = c(rv$categorical, rv$logical)
          cols[["meta-data"]] = rv$meta
          
          column_select_id = paste("columns", idnum, sep = "")
          selectInput(inputId = column_select_id, label = "column(s)", 
                      choices = cols, multiple = TRUE, width = '100%', 
                      selected = rv$measure_selectInput_values[[column_select_id]])
        })
        
      )
    )
    
    
    
    
    #local() ensures that the following ui elements (which are functions) have ther own scope,
    #otherwise they would be identical when they're all evaluated in the browser at once.
    # selectUI = local({
    #   idnuml = idnum
    #   ui = list()
    #   #ui list will have consistently named members so they can be accessed or deleted systematically
    #   buttonName = paste("remove", idnuml, sep = "")
    #   ui[[buttonName]] = div(
    #     style = "display: inline-block;vertical-align:top; position:relative; top: 25px",
    #     renderUI({
    #       actionButton(inputId = buttonName, label = "remove")
    #     })
    #   )
    #   
    #   opselectname = paste("opselect", idnuml, sep = "")
    #   ui[[opselectname]] = div(
    #     style = "display: inline-block;vertical-align:top;",
    #     renderUI({
    #       data = rv$inputdata
    #       ops = list()
    #       ops[["stats"]] = c("mean", "median", "min", "max", "range", "std.dev", "trimed.mean", "mad",
    #                          "skew", "kurtosis", "std.error", "entropy", "n", "sum", "mode")
    #       
    #       ops[["single cat"]] = c("count.trans")
    #       ops[["multi cat"]] = c("percent.true", "count.visits", 
    #                              "avg.run.length", "min.run.length", "max.run.length")
    #       pvrv$ops = ops
    #       #single vs multi is a distinction that only exists under the hood
    #       #to tell the UI how to generate the text displayed for the phenovector.
    #       #combine choices for select input
    #       ch = list()
    #       ch[["stats"]] = ops[["stats"]]
    #       ch[["logical / categorical"]] = unlist(c(ops[["single cat"]], ops[["multi cat"]]))
    #       
    #       id = paste("operations", idnuml, sep = "")
    #       selectInput(inputId = id, label = "measure(s)", multiple = TRUE,
    #                   choices = ch, width = 250, selected = input[[id]])
    #     })
    #   )
    #   colselectname = paste("colselect", idnuml, sep = "")
    #   ui[[colselectname]] = div(
    #     style = "display: inline-block;vertical-align:top;",
    #     renderUI({
    #       data = rv$inputdata
    #       # cols = colnames(data[[1]])
    #       cols = list()
    #       cols[["numeric"]] = rv$numeric
    #       cols[["logical / categorical"]] = c(rv$categorical, rv$logical)
    #       cols[["meta-data"]] = rv$meta
    #       id = paste("columns", idnuml, sep = "")
    #       
    #       selectInput(inputId = id, label = "column operand(s)", multiple = TRUE,
    #                   choices = cols, width = 250, selected = input[[id]])
    #     })
    #   )
    #   ui[[paste("br", idnuml, sep = "")]] = br()
    #   ui
    # })
    
    #pvrv$selectUIlist = c(selectList, selectUI)
  })
  
  #BUILD PHENOVECTORS
  observeEvent(input$pvbutton, {
    disable("pvbutton")
    build_phenovectors(input, rv)
    #reset data that depends on phenovectors
    rv$cluster_previews_at_thresholds = NULL 
    rv$pca = NULL
    enable("pvbutton")
  })
  
  #INFO DIALOG
  observeEvent(input$pvinfo, {
    showModal(
      modalDialog(
        easyClose = TRUE,
        title = "Building Custom Features",
        HTML(paste("Create features by selecting one or more operations to be
                   applied to one or more columns in the sequence data frame<br><br>",
                   "DeepFeats default phenovector components assume the presence of certain named columns.<br><br>",
                   "If the resulf of applying an operation to a column is NA, it will be set to zero")),
        hr(),
        h5("Summary Statistics"),
        HTML(paste("<ul><li>Apply a statistical measurement over a column of data,",
                  "producing one phenovector component</li></ul>")),
        h5("Logical / Categorical measurements"),
        HTML(paste("<ul>
                   <li><b>count.trans</b> - Produces one phenovector component counting",
                    "the total number of transitions between all unique values in a column.</li>",
                   "<li><b>percent.true</b> - Produces multiple components per column,",
                    "one for each unique value (category). Each component measures the",
                    "proportion of the column which has that value. (This also happens",
                    "to work as a 'one-hot' encoding for meta-data columns)</li>",
                   "<li><b>count.visits</b> - Produces multiple components per column,",
                    "each counting the number of transistions to a single category.</li>",
                   "<li><b>(avg/min/max) run.length</b> - Produces multiple components per column,",
                    "measuring the length of continuous runs of a single value.</li></ul>"))
        
      )
    )
      
  })
  
  observeEvent(input$pvNext, {
    updateNavbarPage(session, inputId = "stages", selected = "Tuning")
  })
  
  observeEvent(input$saveButton3, {
    disable("saveButton3")
    rv$save_app_data(rv)
    enable("saveButton3")
  })
  
  observeEvent(input$useDefault, {
    showModal(
      modalDialog(
        title = "Deepfeats default phenovector components",
        easyClose = TRUE,
        renderUI({
          selected = isolate(rv$default_features_included)
          if(is.null(selected)) selected = names_of_default_features
          checkboxGroupInput(
            inputId = "defaultFeaturesCheckbox", label = NULL,
            choices = c(names_of_default_features, "pause.before", "pause.after"),
            selected = selected
          )
        })
      )
    )
  })
  
  #saves the values from the dialog box into rv.
  #other UI reacts to rv$default_features_included
  observeEvent(input$defaultFeaturesCheckbox, ignoreNULL = FALSE, {
    #this event can be triggered when input$defaultFeaturesCheckbox is null,
    #which can happen in two ways: the UI has never been loaded, or all boxes were deselected.
    #if the UI has never been loaded (input$useDefault will be NULL), we want to keep the saved values
    if(is.null(input$useDefault)) return()
    rv$default_features_included = input$defaultFeaturesCheckbox
  })
  
  output$pvBody = renderUI({
    if(is.null(rv$sequence_coordinates))
    {
      return(h6("finish parsing sequences"))
    }

    sidebarLayout(
      sidebarPanel(
        width = 6,
        #opens the default feature selection dialog box
        actionButton(inputId = "useDefault", label = "use DeepFeats default features"), br(), br(),
        renderUI({
          number_of_features = length(rv$all_feature_names)
          m = "features"
          if(number_of_features == 1){
            m = "feature"
          }
          HTML(
            paste("<b>", number_of_features, " ", m, "</b>")
          )
        }),
        ###########################################
        #prints the phenovector feature names
        renderText({
          features = rv$all_feature_names
          string = paste(features, collapse = ", ")
          string = paste("<", string, ">", sep = "")
          string
        }), 
        hr(),
        ###########################################
        ###########################################
        #renders all the UI elements fo adding custom features
        renderUI({
          #rv$measure_select_UI_list
          uilist = rv$measure_select_UI_list
          if(is.null(uilist))
          {
            build_measure_select_UI_from_saved(input, rv, pvrv)
          }
          rv$measure_select_UI_list
        }),
        fluidRow(
          column(
            width = 3,
            actionButton(inputId = "addbutton", label = "add custom features")
          ),
          column(
            width = 1,
            actionButton(inputId = "pvinfo", label = NULL, icon = icon("info-circle", lib = "font-awesome"))
          )
        ),
        ###########################################
        ###########################################
        br(),
        checkboxInput(inputId = "center", label = "center position tracking data relative to sequence start", value = TRUE),
        hr(),
        renderUI({
          
          sequence_list = rv$sequence_list
          saved_landmark_values = rv$saved_landmark_inputs
          sets = names(sequence_list)
          setnames = rep(NA, length(sets))
          for(s in 1:length(sets))
          {
            from_col_id = paste('landmarkColumnFrom', sets[s], sep = '')
            to_col_id = paste('landmarkColumnTo', sets[s], sep = '')
            from_col = saved_landmark_values[[from_col_id]]
            to_col = saved_landmark_values[[to_col_id]]
            
            setname = paste('set ', s, ' (', from_col, '->', to_col, ')', sep = '')
            setnames[s] = setname
          }

          checkboxGroupInput(inputId = 'landmarkSetsForPV', label = 'build phenovectors for', 
                             choiceValues = sets, choiceNames = setnames, selected = sets)
        }),
        hr(),
        fluidRow(
          renderUI({
            if(length(input$landmarkSetsForPV) == 0 | length(rv$all_feature_names) == 0) return()
            column(
              width = 3,
              actionButton(inputId = "pvbutton", label = "build phenovectors")
            )
              
            # if(length(rv$all_feature_names) > 0){
            #   column(
            #     width = 3,
            #     actionButton(inputId = "pvbutton", label = "build phenovectors")
            #   )
            # }
          })
        ),
        br(),
        fluidRow(
          column(
            width = 4,
            actionButton(inputId = "saveButton3", label = "save progress", 
                         style = rv$blue_button_style, icon = icon("save"))
          ),
          column(
            width = 3,
            renderUI({
              if(is.null(rv$rawPhenovectors)) return()
              actionButton(inputId = "pvNext", label = "next", 
                           style = rv$blue_button_style, icon = icon("step-forward"))
            })
          )
        )
        # renderUI({
        #   #show errors if there are any
        #   err = pvrv$errors
        #   if(length(err) > 0){
        #     errs = paste(err, collapse = ", ")
        #     message = paste("the following vector components were omitted:", errs)
        #     tags$p(style = "color:red", message)
        #   }
        # })
      ),
      mainPanel(
        width = 6,
        tabsetPanel(
          tabPanel(
            title = "raw phenovectors", br(),
            DT::renderDataTable({
              data = rv$rawPhenovectors
              if(is.null(data)) return()
              round(rv$rawPhenovectors, digits = 3)
            })
          ),
          tabPanel(
            title = "normalized by row", br(),
            DT::renderDataTable({
              data = rv$rowNormPhenovectors
              if(is.null(data)) return()
              round(rv$rowNormPhenovectors, digits = 3)
            })
          ),
          tabPanel(
            title = "normalized  by column", br(),
            DT::renderDataTable(rownames = TRUE,{
              data = rv$colNormPhenovectors
              if(is.null(data)) return()
              round(data, digits = 3)
            })
          )
        )
      )
    )
  })
}