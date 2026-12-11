excUI = fluidPage(
  titlePanel("Sequence Finder"),
  uiOutput("excBody")
)

#loops through each file and parses sequences based on a logical column.
#stores the results in 'rv$sequences' as a Nx3 dataframe with CIMAR rownames.
#columns are "file", "start" and "end" (coordinates are relative to each file)
find_sequences1 = function(input, rv){
  #disable("excbutton")
  
  list_of_dataframes = rv$inputdata
  num_files = length(list_of_dataframes)

  parsingFactor = input$parsingFactor
  flip = input$flip
  NAbv = input$NAbv
  meta = rv$meta
  
  #sequences will be stored in a nx3 data frame (built with rbind())
  #with CIMAR rownames and columns: "file" (number), "start", "end"
  sequences = NULL
  sequences_per_file = rep(NA, num_files)
  
  withProgress(message = "finding sequences", {
    for(file in 1:num_files)
    {
      file_dataframe = list_of_dataframes[[file]]
      parsing_column = file_dataframe[[parsingFactor]]
      
      #TODO generalize like before, ignore for now
      parsing_column[is.na(parsing_column)] = NAbv
      parsing_column = as.numeric(parsing_column)
      # parsingColumn = fileDataframe[[parsingFactor]]
      # #in case the logical column isn't 0s and 1s
      # parsingColumn[grep("t|y", parsingColumn, ignore.case = T)] = 1
      # parsingColumn[grep("f|n", parsingColumn, ignore.case = T)] = 0
      # parsingColumn[is.na(parsingColumn)] = NAbv
      # parsingColumn = as.numeric(parsingColumn)
      
      f = as.numeric(flip)
      #pad data on both sides with number corresponding to 'no excursion'
      padded_column = c(f, parsing_column, f)
      dif = diff(padded_column) #take the 'derivative' to find transitions
      #trialtemp = c(f, as.numeric(parsingColumn), f)
      #dif = diff(trialtemp) #take the difference to find transitions
      if(flip){
        starts = which(dif == -1)
        ends = which(dif == 1)
      } else {
        starts = which(dif == 1)
        ends = which(dif == -1)
      }
      #excCoor = list()
      
      cimar_meta = c()
      #ALTERNATIVE CIMAR CONTAINING ALL META INFO
      for(metaCol in 1:length(meta))
      {
        meta_colname = meta[metaCol]
        value = file_dataframe[1,meta_colname] #only the first value matters for meta data by definition
        names(value) = meta_colname
        cimar_meta = c(cimar_meta, paste(meta_colname, "=", value, sep = ""))
      }
      cimar_meta = paste(cimar_meta, collapse = ";")
      
      #for each sequence in this file
      for(s in 1:length(starts))
      {
        start = starts[s]
        end = ends[s]
        
        #this is a bandaid fix to match the previous implementation
        end = min(end, nrow(file_dataframe))
        #append the start and stop row info on the CIMAR
        startstopRow = paste(start, end, sep = "->")
        seq = paste("seq", s, sep = "")
        seqinfo = paste(startstopRow, seq, sep = ".")

        sequence_row = t(as.matrix(c(file, s, start, end)))
        rownames(sequence_row) = paste(cimar_meta, seqinfo, sep = "~")
        sequences = rbind(sequences, sequence_row)
      }
      
      sequences_per_file[file] = length(starts)
      
      if(file %% 5 == 0)
      {
        incProgress(5/num_files, detail = paste("file", file, "/", num_files))
      }
    }
  })
  

  colnames(sequences) = c("file", "seq", "start", "stop")
  sequences = as.data.frame(sequences)
  rv$sequence_coordinates = sequences
  rv$sequences_per_file = sequences_per_file
  
}

find_sequences2 = function(input, rv){
  #disable("excbutton")
  
  list_of_dataframes = rv$inputdata
  num_files = length(list_of_dataframes)
  
  parsingFactor = input$parsingFactor
  flip = input$flip
  NAbv = input$NAbv
  meta = rv$meta
  min_length = round(rv$min_seq_length)
  
  #sequences will be stored in a nx3 data frame (built with rbind())
  #with CIMAR rownames and columns: "file" (number), "start", "end"
  sequences = NULL
  sequences_per_file = rep(NA, num_files)
  discarded_seq = 0
  
  withProgress(message = "finding sequences", value = 0, {
    for(file in 1:num_files)
    {
      file_dataframe = list_of_dataframes[[file]]
      parsing_column = file_dataframe[[parsingFactor]]
      
      #TODO generalize like before, ignore for now
      parsing_column[is.na(parsing_column)] = NAbv
      parsing_column = as.numeric(parsing_column)
      # parsingColumn = fileDataframe[[parsingFactor]]
      # #in case the logical column isn't 0s and 1s
      # parsingColumn[grep("t|y", parsingColumn, ignore.case = T)] = 1
      # parsingColumn[grep("f|n", parsingColumn, ignore.case = T)] = 0
      # parsingColumn[is.na(parsingColumn)] = NAbv
      # parsingColumn = as.numeric(parsingColumn)
      
      f = as.numeric(flip)
      
      #pad data on both sides with number corresponding to 'no excursion'
      padded_column = c(f, parsing_column, f)

      exc_indices = NULL
      for(i in 2:(length(padded_column) - 1))
      {
        if(padded_column[i] == as.numeric(!f))
        {
          exc_indices = c(exc_indices, i)
        }
        else
        {
          if(length(exc_indices) < min_length & length(exc_indices) > 0)
          {
            discarded_seq = discarded_seq + 1
            padded_column[exc_indices] = f
          }
          exc_indices = NULL
        }
      }

      
      dif = diff(padded_column) #take the 'derivative' to find transitions
      #trialtemp = c(f, as.numeric(parsingColumn), f)
      #dif = diff(trialtemp) #take the difference to find transitions
      if(flip){
        starts = which(dif == -1)
        ends = which(dif == 1)
      } else {
        starts = which(dif == 1)
        ends = which(dif == -1)
      }
      #excCoor = list()
      
      cimar_meta = c()
      #ALTERNATIVE CIMAR CONTAINING ALL META INFO
      for(metaCol in 1:length(meta))
      {
        meta_colname = meta[metaCol]
        value = file_dataframe[1,meta_colname] #only the first value matters for meta data by definition
        names(value) = meta_colname
        cimar_meta = c(cimar_meta, paste(meta_colname, "=", value, sep = ""))
      }
      cimar_meta = paste(cimar_meta, collapse = ";")
      
      #for each sequence in this file
      for(s in 1:length(starts))
      {
        start = starts[s]
        end = ends[s]
        
        #this is a bandaid fix to match the previous implementation
        end = min(end, nrow(file_dataframe))
        #append the start and stop row info on the CIMAR
        startstopRow = paste(start, end, sep = "->")
        seq = paste("seq", s, sep = "")
        seqinfo = paste(startstopRow, seq, sep = ".")
        
        sequence_row = t(as.matrix(c(file, s, start, end)))
        rownames(sequence_row) = paste(cimar_meta, seqinfo, sep = "~")
        sequences = rbind(sequences, sequence_row)
      }
      
      sequences_per_file[file] = length(starts)
      
      if(file %% 5 == 0)
      {
        incProgress(5/num_files, detail = paste("file", file, "/", num_files))
      }
    }
  })
  
  
  colnames(sequences) = c("file", "seq", "start", "stop")
  sequences = as.data.frame(sequences)
  rv$sequence_coordinates = sequences
  rv$sequences_per_file = sequences_per_file
  rv$discarded_seq_below_min = discarded_seq
}


find_sequences = function(input, rv){
  
  list_of_dataframes = rv$inputdata
  numfiles = length(list_of_dataframes)
  meta = rv$meta
  
  # froms = grep('landmarkColumnFrom', names(input))
  # tos = grep('landmarkColumnTo', names(input))
  # fromlog = grep('fromLogicl', names(input))
  # tolog = grep('toLogical', names(input))
  
  max_idnum = isolate(rv$landmark_input_idnum)
  if(length(max_idnum) == 0) return()
  
  saved_landmark_values = rv$saved_landmark_inputs
  
  sequences = rbind()
  sequences_per_file = rep(NA, numfiles)
  discarded_seq = 0
  sequence_list = list() #alternative storage to 'sequences' 
  #that organizes them by files, then landmark sets
  
  sequence_counts = list()
  
  #count the landmard set upwards, since not all idnums are used
  withProgress(value = 0, message = 'finding sequences',{
    land_set = 0
    for(idnum in 1:max_idnum)
    {
      #get the id's for each saved landmark setting
      from_col_id = paste('landmarkColumnFrom', idnum, sep = '')
      to_col_id = paste('landmarkColumnTo', idnum, sep = '')
      from_logical_id = paste('fromLogical', idnum, sep = '')
      to_logical_id = paste('toLogical', idnum, sep = '')
      from_na_id = paste('fromNA', idnum, sep = '')
      to_na_id = paste('toNA', idnum, sep = '')
      min_id = paste('minSeqLength', idnum, sep = '')
      filter_id = paste('landmarkFilter', idnum, sep = '')
      
      #extract the landmark settings from the saved list -
      #if the 'from' and 'to' values are NULL, 
      #then this landmark set does not exist (id numbers can be skipped)
      from_col = saved_landmark_values[[from_col_id]]
      to_col = saved_landmark_values[[to_col_id]]
      from_log = saved_landmark_values[[from_logical_id]]
      to_log = saved_landmark_values[[to_logical_id]]
      from_na = saved_landmark_values[[from_na_id]]
      to_na = saved_landmark_values[[to_na_id]]
      minlen = saved_landmark_values[[min_id]]
      filter = saved_landmark_values[[filter_id]]
      if(length(filter) == 0) filter = NA
      
      if(is.null(from_col) | is.null(to_col)) next
      
      #if we reach this point, this set exists
      land_set = land_set + 1
      land_set_name = paste('landmarkSet', land_set, sep = '')
      
      setProgress(value = 0, detail = paste('set', land_set) )
      
      sequences_per_file = rep(NA, numfiles)
      discarded_min_per_file = rep(NA, numfiles)
      discarded_filter_per_file = rep(NA, numfiles)
      
      landmark_seqs = list() #for putting into sequence_list
      
      print(paste('finding sequence set', idnum))
      print(paste('from', from_col, 'to', to_col))
      print(paste('fromlog', from_log, 'tolog', to_log))
      print(paste('filter:', filter))
      for(f in 1:numfiles)
      {
        file_dataframe = list_of_dataframes[[f]]
        from_column = file_dataframe[[from_col]]
        to_column = file_dataframe[[to_col]]
        
        from_column[is.na(from_column)] = as.numeric(from_na)
        to_column[is.na(to_column)] = as.numeric(to_na)
        
        #sequences to filter by:
        #only consider the 'filter' landmark set, and this file
        filter_seqs = sequence_list[[as.character(filter)]][[as.character(f)]]
        #default behavior pretends one large outer sequence contains all inner ones
        container_start = 0
        container_stop = length(from_column)
        
        start_row = NULL
        start_stops = rbind()
        discarded_min = 0
        discarded_filter = 0
        
        file_end = length(from_column)
        
        for(i in 2:(length(from_column) - 1))
        {
          start = from_column[i] - from_column[i-1]
          end = to_column[i+1] - to_column[i]
          #check if the start condition is met
          if(start == from_log)
          {
            start_row = i
            # print(paste('start', i))
            #if this set is being filtered, find the most recent outer sequence 
            #that could contain this inner one
            if(!is.null(filter_seqs))
            {
              filter_starts = filter_seqs$start# [,3]
              filter_stops = filter_seqs$stop#[,4]
              #the outer sequence should start before the inner sequence
              container_index = which(filter_starts <= i)
              if(length(container_index) > 0)
              {
                #it should be the most recent such outer sequence
                container_index = container_index[length(container_index)]
                container_start = filter_starts[container_index]
                container_stop = filter_stops[container_index]
              } else {
                #if there is no outer sequence that starts earlier,
                #record it for the end condition to check
                container_start = NULL
              }
            }
          }
          #check if the end condition is met

          #cat(i); cat('.')
          if(!is.null(start_row) & (end == to_log | (i+1) == length(from_column)))
          {
            
            #if this sequence is at least the minimum length
            len = i - start_row + 1
            if(len >= minlen)
            {
              #print(paste('end', i))
              #if this sequence passes the filter
              passed_filter = FALSE
              if(!is.null(container_start)) #NULL means no outer sequence starts earlier than this one
              {
                if(container_stop >= i)
                {
                  #if the outer sequence ends after this inner one ends, 
                  #this sequence is well contained and should be saved
                  exc = c(start_row, i)
                  start_stops = rbind(start_stops, exc)
                  
                  passed_filter = TRUE
                }
              }
              #if it failed the filter, throw it away
              if(!passed_filter) discarded_filter = discarded_filter + 1
              
            } else {
              #otherwise throw it away
              discarded_min = discarded_min + 1
            }
            
            start_row = NULL
          }
          
        }
        
        start_stops = cbind(idnum, f, 1:nrow(start_stops), start_stops)
        sequences_per_file[f] = nrow(start_stops)
        discarded_min_per_file[f] = discarded_min
        discarded_filter_per_file[f] = discarded_filter
        #discarded_seq = discarded_seq + discarded_min
        #colnames(start_stops) = c('file', 'seq', 'start', 'stop')
        
        
        
        cimar_meta = c()
        #ALTERNATIVE CIMAR CONTAINING ALL META INFO
        for(metaCol in 1:length(meta))
        {
          meta_colname = meta[metaCol]
          value = file_dataframe[1,meta_colname] #only the first value matters for meta data by definition
          names(value) = meta_colname
          cimar_meta = c(cimar_meta, paste(meta_colname, "=", value, sep = ""))
        }
        #cimar_meta = c(cimar_meta, paste('landmarks=', from_col, '->', to_col, sep = ''))
        cimar_meta = c(cimar_meta, paste('landmarkSet=', land_set, sep = ''))
        
        
        cimar_meta = paste(cimar_meta, collapse = ";")
        
        
        cimars = paste(cimar_meta, ';coords=', start_stops[,3], '->', start_stops[,4], 
                       ';order=', 1:nrow(start_stops), ';', sep = '')
        
        
        
        colnames(start_stops) = c("landmarkSet", "file", "seq", "start", "stop")
        rownames(start_stops) = cimars
        sequences = rbind(sequences, start_stops)
        
        # file_list = sequence_list[[as.character(f)]]
        # if(is.null(file_list)) file_list = list()
        # file_list[[as.character(idnum)]] = start_stops #use idnum, not land_set, for easy filtering
        # sequence_list[[as.character(f)]] = file_list
        landmark_seqs[[as.character(f)]] = as.data.frame(start_stops)
        
        
        incProgress(amount = 1/numfiles, 
                    detail = paste('set ', land_set, ', file ', f, ' / ', numfiles, sep = ''))
        
      }
      #use idnum, not land_set, for easy filtering
      sequence_list[[as.character(idnum)]] = landmark_seqs 
      
      counts = data.frame('total' = sequences_per_file,
                          'discarded_min' = discarded_min_per_file,
                          'discarded_filter' = discarded_filter_per_file)
      sequence_counts[[land_set_name]] = counts
      
    }
  })

  
  colnames(sequences) = c("landmarkSet", "file", "seq", "start", "stop")
  sequences = as.data.frame(sequences)
  rv$sequence_coordinates = sequences
  rv$sequence_counts = sequence_counts
  rv$sequence_list = sequence_list
}

#returns the indices of a subsample of scatterplot points based on a resolution setting.
resolution_subsample = function(max_points, resolution){
  num_points = max_points
  num_points = switch(
    resolution,
    "full" = num_points,
    "high" = min(5000, num_points / 10),
    "med" = min(2500, num_points / 20),
    "low" = min(1000, num_points / 40)
  )
  #in case there are less than num_points in the file
  num_points = min(num_points, max_points)
  
  step = ceiling(max_points / num_points)
  sample_indices = seq.int(from = 1, by = step, length.out = num_points)
  sample_indices = sample_indices[sample_indices < max_points] #in case there's overflow
  sample_indices = c(sample_indices, max_points) #always include the last point
  return(sample_indices)
}

#functions that draw the 3d scatterplots (in shiny or a PDF)
draw_file_3Dscatterplot = function(input, rv){
  
  view_file = as.numeric(input$viewFile3D)
  view_set = input$viewLandmarkSet3D
  view_seq = as.numeric(input$viewSequence3D)
  
  if(length(view_file) == 0 | length(view_seq) == 0) return()
  
  sequence_list = rv$sequence_list
  sequences = sequence_list[[view_set]][[view_file]]
  seq_start = sequences$start[view_seq]# sequences[view_seq,3]
  seq_end = sequences$stop[view_seq] #sequences[view_seq,4]
  seq_indices = seq_start:seq_end
  
  
  file_dataframe = rv$inputdata[[view_file]]
  
  file_x = file_dataframe[[rv$movement[1]]]
  file_y = file_dataframe[[rv$movement[2]]]
  file_time = file_dataframe[[rv$recordingTime]]
  
  num_points = max_points = length(file_x)
  
  line_width = rep(input$scatterLineWidth, max_points)
  line_type = rep(1, max_points)
  #find out if the indices of an outer sequence if there is one
  outer_seq_indices = 1:max_points
  saved_landmark_values = rv$saved_landmark_inputs
  filter_id = paste('landmarkFilter', view_set, sep = '')
  outer_set = saved_landmark_values[[filter_id]]

  if(!is.null(outer_set))
  {
    if(outer_set != 'NA')
    {
      outer_seqs = as.data.frame(sequence_list[[outer_set]][[view_file]])
      indices = which(outer_seqs$start <= seq_start)
      index = indices[length(indices)]
      print('outer set')
      print(outer_set)
      print(dim(outer_seqs))
      print(seq_start)
      print(outer_seqs$start)
      print(indices)
      outer_seq_indices = (outer_seqs$start[index]):(outer_seqs$stop[index])
      #print('inside ot')
    }
    
  }
  line_type[-outer_seq_indices] = 3
  line_width[-outer_seq_indices] = input$scatterLineWidth / 2
  
  if(input$scatterColorType == "main / highlight")
  {
    colors = rep(input$plotColor, max_points)
    #gray out everything but the outer sequence
    colors = gray_out_colors(colors, outer_seq_indices)
    #highlight the selected sequence
    colors[seq_indices] = input$highlightColor
  }
  else if(input$scatterColorType == "gradient")
  {
    if(is.null(input$scatterColorGradient)) return()

    palette = switch (input$scatterColorGradient,
      "rainbow" = rainbow,
      "magma" = magma,
      "viridis" = viridis,
      "heat" = heat.colors,
      "two-color" = {
        if(is.null(input$color1) | is.null(input$color2)) return()
        colorRampPalette(c(input$color1, input$color2))
      }
    )
    colors = palette(max_points)
  }
  else if(input$scatterColorType == "velocity")
  {
    if(is.null(input$slowColor)) return()

    color_range = colorRampPalette(c(input$slowColor, input$fastColor))(40)
    
    dif_x = diff(file_x)
    dif_y = diff(file_y)
    speed = sqrt(dif_x^2 + dif_y^2)

    #index into the color palette using the proportion of max speed (half max for aesthetics)
    fastest = max(speed) / 2
    speed = floor(40 * speed / fastest) + 1 
    speed[speed > 40] = 40
    colors = color_range[speed]
  }
  #colors = rep(input$plotColor, max_points)
  
  #line_type[1:100]  = 1
  
  #colors[seq_indices] = input$highlightColor
  if(input$scatterColorType == "main / highlight")
  {
    line_width[seq_indices] = input$scatterLineWidth * 2
  }
  
  #down sample based on resolution input from the UI
  resolution = input$rez
  sample_indices = resolution_subsample(max_points, resolution)
  
  file_x = file_x[sample_indices]
  file_y = file_y[sample_indices]
  file_time = file_time[sample_indices]
  
  colors = colors[sample_indices]
  line_width = line_width[sample_indices]
  line_type = line_type[sample_indices]
  

  xlims = c(min(file_x), max(file_x))
  ylims = c(min(file_y), max(file_y))
  zlims = c(0, max(file_time))
  
  theta = input$theta
  phi = input$phi
  
  margins = par()$mar
  margins[4] = 0 #no right margin
  par(mar = margins/2)
  scatter3D(file_x,file_y,file_time, phi = phi, theta = theta, bty = input$scatterBoxType, 
            type = "l", lwd = line_width, colkey = FALSE, col = colors,
            xlim = xlims, ylim = ylims, zlim = zlims, lty = line_type,
            ticktype = "detailed", zlab = "time (sec)",
            main = "Coordinates for Entire File")
  
  
  
  max_idnum = isolate(rv$arena_landmark_idnum)
  saved_arena_landmarks = rv$saved_arena_landmarks
  if(length(max_idnum) == 0) return()
  for(idnum in 1:max_idnum)
  {
    ui_block = isolate(rv$arena_landmark_ui_list[[as.character(idnum)]])
    if(is.null(ui_block)) next
    landmark_name_id = paste('arenaLandmarkName', idnum, sep = '')
    landmark_x_id = paste('arenaLandmarkX', idnum, sep = '')
    landmark_y_id = paste('arenaLandmarkY', idnum, sep = '')
    landmark_color_id = paste('arenaLandmarkColor', idnum, sep = '')
    
    colnamex = saved_arena_landmarks[[landmark_x_id]]
    colnamey = saved_arena_landmarks[[landmark_y_id]]
    color = saved_arena_landmarks[[landmark_color_id]]
    x = rep(file_dataframe[[colnamex]][1], 3)
    y = rep(file_dataframe[[colnamey]][1], 3)
    
    z = c(file_time[1], file_time[1]+0.001, file_time[length(file_time)])
    colors = rep(color, 3)
    width = c(10, 3, 3)
    
    scatter3D(x,y,z, type = 'l', add = TRUE, 
              col = colors, lty = 3, colkey = FALSE, lwd = width)
    
  }
  
}

draw_sequence_3Dscatterplot = function(input, rv){
  view_file = as.numeric(input$viewFile3D)
  view_seq = as.numeric(input$viewSequence3D)
  view_set = input$viewLandmarkSet3D
  view_nested_set = input$viewNestedLandmarkSet3D
  view_nested_seq = as.numeric(input$viewNestedSeq3D)
  
  
  if(length(view_file) == 0 | length(view_seq) == 0) return()
  
  
  sequence_list = rv$sequence_list
  sequences = sequence_list[[view_set]][[view_file]]
  seq_start = sequences$start[view_seq] #sequences[view_seq,3]
  seq_end = sequences$stop[view_seq] #sequences[view_seq,4]
  seq_indices = seq_start:seq_end
  
  
  # sequences = rv$sequence_coordinates
  # rownames(sequences) = NULL
  # file_block = sequences[sequences$file == view_file,]
  # 
  # seq_start = file_block[view_seq,3]
  # seq_end = file_block[view_seq,4]
  # seq_indices = seq_start:seq_end
  
  
  file_dataframe = rv$inputdata[[view_file]]
  
  file_x = file_dataframe[[rv$movement[1]]]
  file_y = file_dataframe[[rv$movement[2]]]
  file_time = file_dataframe[[rv$recordingTime]]
  
  
  
  x = file_x[seq_indices]
  y = file_y[seq_indices]
  t = file_time[seq_indices]
  
  #determine the plot limits based on the entire file
  xlims = c(min(file_x), max(file_x))
  ylims = c(min(file_y), max(file_y))
  zlims = c(min(t), max(t))
  
  
  max_points = length(x)
  
  if(input$scatterColorType == "main / highlight")
  {
    colors = rep(input$highlightColor, max_points)
    if(length(view_nested_seq) > 0)
    {
      sequences = sequence_list[[view_nested_set]][[view_file]]
      seq_start = sequences$start[view_nested_seq]# sequences[view_nested_seq,3]
      seq_end = sequences$stop[view_nested_seq]# sequences[view_nested_seq,4]
      nested_seq_indices = seq_start:seq_end
      nested_seq_indices = nested_seq_indices - seq_indices[1] + 1
      colors[nested_seq_indices] = input$plotColor
    }
    
  }
  else if(input$scatterColorType == "gradient")
  {
    if(is.null(input$scatterColorGradient)) return()
    palette = switch (input$scatterColorGradient,
                      "rainbow" = rainbow,
                      "magma" = magma,
                      "viridis" = viridis,
                      "heat" = heat.colors,
                      "two-color" = {
                        if(is.null(input$color1) | is.null(input$color2)) return()
                        colorRampPalette(c(input$color1, input$color2))
                      }
    )
    colors = palette(max_points)
  }
  else if(input$scatterColorType == "velocity")
  {
    if(is.null(input$slowColor)) return()
    
    color_range = colorRampPalette(c(input$slowColor, input$fastColor))(40)
    
    dif_x = diff(x)
    dif_y = diff(y)
    speed = sqrt(dif_x^2 + dif_y^2)

    #index into the color palette using the proportion of max speed (half max for aesthetics)
    fastest = max(speed) / 2
    speed = floor(40 * speed / fastest) + 1 
    speed[speed > 40] = 40
    colors = color_range[speed]
  }
  #colors = rep(input$highlightColor, max_points)
  line_width = rep(input$scatterLineWidth * 2, max_points)
  
  #down sample based on resolution input from the UI
  resolution = input$rez
  sample_indices = resolution_subsample(max_points, resolution)
  
  x = x[sample_indices]
  y = y[sample_indices]
  t = t[sample_indices]
  
  colors = colors[sample_indices]
  line_width = line_width[sample_indices]
  
  theta = input$theta
  phi = input$phi
  
  duration = t[length(t)] - t[1]
  if(duration > 60)
  {
    duration = round(duration / 60, digits = 2)
    duration = paste(duration, "minutes")
  }
  else
  {
    duration = round(duration, digits = 2)
    duration = paste(duration, "seconds")
  }
  title = paste("Coordinates for sequence ", view_seq, " (", duration, ") ", sep = "")
  
  margins = par()$mar
  margins[4] = 0 #no right margin
  par(mar = margins/2)
  scatter3D(x,y,t, phi = phi, theta = theta, bty = input$scatterBoxType, 
            type = "l", lwd = line_width, colkey = FALSE, col = colors,
            xlim = xlims, ylim = ylims, zlim = zlims,
            ticktype = "detailed", zlab = "time (sec)",
            main = title)
  
  
  
  max_idnum = isolate(rv$arena_landmark_idnum)
  saved_arena_landmarks = rv$saved_arena_landmarks
  if(length(max_idnum) == 0) return()
  for(idnum in 1:max_idnum)
  {
    ui_block = isolate(rv$arena_landmark_ui_list[[as.character(idnum)]])
    if(is.null(ui_block)) next
    landmark_name_id = paste('arenaLandmarkName', idnum, sep = '')
    landmark_x_id = paste('arenaLandmarkX', idnum, sep = '')
    landmark_y_id = paste('arenaLandmarkY', idnum, sep = '')
    landmark_color_id = paste('arenaLandmarkColor', idnum, sep = '')
    
    colnamex = saved_arena_landmarks[[landmark_x_id]]
    colnamey = saved_arena_landmarks[[landmark_y_id]]
    color = saved_arena_landmarks[[landmark_color_id]]
    x = rep(file_dataframe[[colnamex]][1], 3)
    y = rep(file_dataframe[[colnamey]][1], 3)
    
    z = c(t[1], t[1]+0.001, t[length(t)])
    colors = rep(color, 3)
    width = c(10, 3, 3)
    
    scatter3D(x,y,z, type = 'l', add = TRUE, 
              col = colors, lty = 3, colkey = FALSE, lwd = width)
    }
}

make_pdf_filename = function(string, input){
  study = input$studyName
  if(nchar(study) > 0)
  {
    name = paste(study, string, sep = "_")
  }
  else {
    name = string
  }
  paste(name, "pdf", sep = ".")
}


file_3Dscatter_pdf = function(input, rv){
  downloadHandler(
    filename = function()
    {
      view_file = as.numeric(input$viewFile3D)
      name = paste("3D_movement_file", view_file, sep = "")
      make_pdf_filename(name, input)
    },
    content = function(filename)
    {
      #pdf(filename, width = 15, height = 6)
      pdf(file = filename)
      draw_file_3Dscatterplot(input, rv)
      dev.off()
    }
      
  )
}
sequence_3Dscatter_pdf = function(input, rv){
  downloadHandler(
    filename = function()
    {
      view_file = as.numeric(input$viewFile3D)
      view_seq = as.numeric(input$viewSequence3D)
      name = paste("3D_movement_file", view_file, "_seq", view_seq,  sep = "")
      make_pdf_filename(name, input)
    },
    content = function(filename)
    {
      #pdf(filename, width = 15, height = 6)
      pdf(file = filename)
      draw_sequence_3Dscatterplot(input, rv)
      dev.off()
    }
    
  )
}


excServer = function(input, output, session, rv){
  

  observeEvent(input$excbutton, {
    disable("excbutton")
    #findExcursions(input, session, rv, rgeneralTable, r_excCoor, r_new_seq, q)
    find_sequences(input, rv)
    enable("excbutton")
    updateTabsetPanel(session, inputId = "exctabset", selected = "Summary")
  })
  
  observeEvent(input$saveButton2, {
    disable("saveButton2")
    rv$save_app_data(rv)
    enable("saveButton2")
  })
  
  observeEvent(input$seqNext, {
    updateNavbarPage(session, inputId = "stages", selected = "Phenovectors")
  })
  #save the user's choice of settings for reloading the app
  #########################################################
  observeEvent(input$parsingMethod, {
    rv$sequence_parsing_method = input$parsingMethod
  })
  observeEvent(input$parsingFactor, {
    rv$parsing_factor = input$parsingFactor
  })
  observeEvent(input$flip, {
    rv$flip_logical = input$flip
  })
  observeEvent(input$NAbv, {
    rv$na_behavior = input$NAbv
  })
  observeEvent(input$minSeqLength, {
    rv$min_seq_length = input$minSeqLength
  })
  #########################################################
  
  #output$seq_phase_3dplot = scatter_pdf_downloadhandler(input, rv)
  
  output$fileScatter3D = renderPlot(height = 525,{
    draw_file_3Dscatterplot(input, rv)
  })
  output$sequenceScatter3D = renderPlot(height = 525,{
    draw_sequence_3Dscatterplot(input, rv)
  })
  
  output$fileScatter3DPDF = file_3Dscatter_pdf(input, rv)
  output$sequenceScatter3DPDF = sequence_3Dscatter_pdf(input, rv)
  
  
  observeEvent(reactiveValuesToList(input), {
    
    ui_list = isolate(rv$landmark_ui_list)
    if(is.null(ui_list)) return()
    #build measure list
    
    saved_landmark_values = list()
    
    max_idnum = isolate(rv$landmark_input_idnum)
    if(length(max_idnum) == 0) return()
    
    for(idnum in 1:max_idnum)
    {
      from_col_id = paste('landmarkColumnFrom', idnum, sep = '')
      to_col_id = paste('landmarkColumnTo', idnum, sep = '')
      from_logical_id = paste('fromLogical', idnum, sep = '')
      to_logical_id = paste('toLogical', idnum, sep = '')
      from_na_id = paste('fromNA', idnum, sep = '')
      to_na_id = paste('toNA', idnum, sep = '')
      min_id = paste('minSeqLength', idnum, sep = '')
      filter_id = paste('landmarkFilter', idnum, sep = '')
            
      remove_button_id = paste('removeLandmark', idnum, sep = '')
      remove_button = input[[remove_button_id]]
      if(is.null(remove_button)) next
      
      
      #if the remove button was pressed
      if(remove_button > 0)
      {
        #remove the ui block
        rv$landmark_ui_list[[as.character(idnum)]] = NULL
        #delete the saved values
        saved_landmark_values[[from_col_id]] = NULL
        saved_landmark_values[[to_col_id]] = NULL
        saved_landmark_values[[from_logical_id]] = NULL
        saved_landmark_values[[to_logical_id]] = NULL
        saved_landmark_values[[from_na_id]] = NULL
        saved_landmark_values[[to_na_id]] = NULL
        saved_landmark_values[[min_id]] = NULL
        saved_landmark_values[[filter_id]] = NULL
        
      } 
      else 
      {
        # from_col = input[[from_col_id]]
        # to_col = input[[to_col_id]]
        #if(any(c(from_col, to_col) == 'select')) next
        
        #add the input values to rv so that the user can reload the app with them.
        #even if they are invalid (either col is 'select'), 
        #since the other UI controls use these values
        saved_landmark_values[[from_col_id]] = input[[from_col_id]]
        saved_landmark_values[[to_col_id]] = input[[to_col_id]]
        saved_landmark_values[[from_logical_id]] = input[[from_logical_id]]
        saved_landmark_values[[to_logical_id]] = input[[to_logical_id]]
        saved_landmark_values[[from_na_id]] = input[[from_na_id]]
        saved_landmark_values[[to_na_id]] = input[[to_na_id]]
        saved_landmark_values[[min_id]] = input[[min_id]]
        saved_landmark_values[[filter_id]] = input[[filter_id]]
      }
      
      
    }
    
    rv$saved_landmark_inputs = saved_landmark_values
  })
  
  
  observeEvent(input$addLandmarkButton, {
    
    
    
    idnum = isolate(rv$landmark_input_idnum) + 1
    if(length(idnum) == 0) idnum = 1
    rv$landmark_input_idnum = idnum
    
    rv$landmark_ui_list[[as.character(idnum)]] = renderUI({
      
      landmarks = isolate(names(rv$landmark_ui_list))
      display_num = which(landmarks == idnum)
      
      ui = list()
      ui[['name']] = fluidRow(
        column(
          width = 2,
          actionButton(inputId = paste('removeLandmark', idnum, sep = ''),
                       label = NULL, icon = icon('times'))
        ),
        column(
          width = 10,
          h4(paste('Landmark Set', display_num))
        )
      )
      #ui[['hr1']] = hr()
      ui[['cols']] = fluidRow(
        column(
          width = 6, style = 'padding-right:0px;',
          renderUI({
            select_col_name = paste('landmarkColumnFrom', idnum, sep = '')
            selectInput(inputId = select_col_name, label = "from:", 
                        choices = c("select", rv$logical), 
                        selected = rv$saved_landmark_inputs[[select_col_name]])
          })
          #actionButton('but1', paste('left', idnum), width = '100%')
        ),
        column(
          width = 6, style = 'padding-left:0px;',
          renderUI({
            select_col_name = paste('landmarkColumnTo', idnum, sep = '')
            selectInput(inputId = select_col_name, label = "to:", 
                        choices = c("select", rv$logical), 
                        selected = rv$saved_landmark_inputs[[select_col_name]])
          })
          #actionButton('but1', paste('right', idnum), width = '100%')
        )
      )
      
      ui[['log']] = fluidRow(
        column(
          width = 6,
          renderUI({
            select_col_name = paste('landmarkColumnFrom', idnum, sep = '')
            col_input = input[[select_col_name]]
            if(length(col_input) == 0) return()
            if(col_input == "select") return()
            radio_name = paste('fromLogical', idnum, sep = '')
            radioButtons(inputId = radio_name, label = NULL,
                         choiceValues = c(1,-1), choiceNames = c('start: 0 -> 1', 'start: 1 -> 0'),
                         selected = rv$saved_landmark_inputs[[radio_name]])
          })
          
        ),
        column(
          width = 6,
          renderUI({
            select_col_name = paste('landmarkColumnTo', idnum, sep = '')
            col_input = input[[select_col_name]]
            if(length(col_input) == 0) return()
            if(col_input == "select") return()
            radio_name = paste('toLogical', idnum, sep = '')
            radioButtons(inputId = radio_name, label = NULL,
                         choiceValues = c(1,-1), choiceNames = c('end: 0 -> 1', 'end: 1 -> 0'),
                         selected = rv$saved_landmark_inputs[[radio_name]])
          })
          
        )
      )
      
      ui[['na']] = fluidRow(
        column(
          width = 6,
          renderUI({
            select_col_name = paste('landmarkColumnFrom', idnum, sep = '')
            col_input = input[[select_col_name]]
            if(length(col_input) == 0) return()
            if(col_input == "select") return()
            radio_name = paste('fromNA', idnum, sep = '')
            radioButtons(inputId = radio_name, label = 'set NA =',
                         choiceValues = c(0, 1), choiceNames = c('0 / FALSE', '1 / TRUE'),
                         selected = rv$saved_landmark_inputs[[radio_name]])
          })
          
        ),
        column(
          width = 6,
          renderUI({
            select_col_name = paste('landmarkColumnTo', idnum, sep = '')
            col_input = input[[select_col_name]]
            if(length(col_input) == 0) return()
            if(col_input == "select") return()
            radio_name = paste('toNA', idnum, sep = '')
            radioButtons(inputId = radio_name, label = 'set NA =',
                         choiceValues = c(0, 1), choiceNames = c('0 / FALSE', '1 / TRUE'),
                         selected = rv$saved_landmark_inputs[[radio_name]])
          })
          
        )
      )
      
      ui[['min']] = renderUI({
        left_col_name = paste('landmarkColumnFrom', idnum, sep = '')
        right_col_name = paste('landmarkColumnTo', idnum, sep = '')
        cols = c(input[[left_col_name]], input[[right_col_name]])
        if(any(cols == 'select')) return()
        
        num_name = paste('minSeqLength', idnum, sep = '')
        saved_val = rv$saved_landmark_inputs[[num_name]]
        if(is.null(saved_val)) saved_val = 30
        minui = list()
        minui[['lab']] = div(
          style = 'display: inline-block; width: 65%',
          h5('minimum sequence length:')
        )
          #h5('minimum sequence length:', style = 'display:inline-block;')
        minui[['num']] = div(
          style = 'display: inline-block; width: 30%',
          numericInput(inputId = num_name, label = NULL,
                       min = 1, step = 1, width = '100%',
                       value = saved_val)
        )
          
        minui
      })
      
      ui[['filter']] = renderUI({
        left_col_name = paste('landmarkColumnFrom', idnum, sep = '')
        right_col_name = paste('landmarkColumnTo', idnum, sep = '')
        cols = c(input[[left_col_name]], input[[right_col_name]])
        if(any(cols == 'select')) return()
        
        
        prev_landmarks = c()
        froms = tos = c()
        for(l in landmarks)
        {
          left_col_name = paste('landmarkColumnFrom', l, sep = '')
          right_col_name = paste('landmarkColumnTo', l, sep = '')
          cols = c(input[[left_col_name]], input[[right_col_name]])
          
          if(!any(cols == 'select') & as.numeric(l) < idnum)
          {
            prev_landmarks = c(prev_landmarks, l)
            froms = c(froms, input[[paste('landmarkColumnFrom', l, sep = '')]])
            tos = c(tos, input[[paste('landmarkColumnTo', l, sep = '')]])
          } 
        }
        #prev_landmarks = landmarks[as.numeric(landmarks) < idnum]
        
        if(length(prev_landmarks) == 0) return()
        
        # froms = input[[paste('landmarkColumnFrom', prev_landmarks, sep = '')]]
        # tos = input[[paste('landmarkColumnTo', prev_landmarks, sep = '')]]
        
        choices = c(NA, prev_landmarks)
        names(choices) = c('no filter', paste('landmark set ', 1:length(prev_landmarks),
                                              ' (', froms, ' -> ', tos, ')', sep = ''))
        
        filter_name = paste('landmarkFilter', idnum, sep = '')
        selectInput(inputId = filter_name, label = 'filter by inclusion in:',
                    choices = choices, selected = rv$saved_landmark_inputs[[filter_name]])
      })
      
      
      ui[['hr2']] = hr()
        
      ui
    })
    
    #rv$landmark_ui_list = landmark_ui
  })
  
  #SIDEBAR LAYOUT FOR THE SEQUENCE FINDER STAGE
  #########################################################
  #########################################################
  #########################################################
  #########################################################
  output$excBody = renderUI({
    if(is.null(rv$inputdata)){
      h6("input data first")
    }
    else {
      sidebarLayout(
        sidebarPanel(
          width = 3,
          renderUI({
            ui = rv$landmark_ui_list
            if(is.null(ui))
            {
              rv$landmark_ui_list = list()
            }
            rv$landmark_ui_list
          }),
          actionButton(inputId = 'addLandmarkButton', label = 'add excursion landmark'),
          hr(),
          actionButton(inputId = 'excbutton', label = 'find sequences'),
          # renderUI({
          #   select = rv$sequence_parsing_method
          #   if(is.null(select)) select = character(0)
          #   radioButtons(inputId = "parsingMethod", label = "parse sequences by:", 
          #                choices = c("logical column" = 1, "movement (not implemented yet)" = 2), selected = select)
          # }),
          # renderUI({
          #   pm = input$parsingMethod
          #   if(length(pm) == 0) return()
          #   if(as.numeric(pm) != 1) return()
          #    
          #   ui = list()
          #   ui[[1]] = renderUI({
          #     select = rv$parsing_factor
          #     if(is.null(select)) select = "select"
          #     selectInput(inputId = "parsingFactor", label = "choose column:", 
          #                 choices = c("select", rv$logical), selected = select)
          #   })
          #     
          #   ui[[2]] = renderUI({
          #     if(is.null(input$flip)) return()
          #     case1 = "within sequence"
          #     case2 = "between sequences"
          #     if(!input$flip){
          #       m = paste("1 / TRUE:", case1, "<br/>0 / FALSE: ", case2)
          #     } else {
          #       m = paste("1 / TRUE:", case2, "<br/>0 / FALSE: ", case1)
          #     }
          #     HTML(m)
          #   })
          #   ui[[3]] = renderUI({
          #     select = rv$flip_logical
          #     if(is.null(select)) select = FALSE
          #     checkboxInput(inputId = "flip", value = select, label = "flip logical")
          #   })
          #     
          #   ui[[4]] = renderUI({
          #     select = rv$na_behavior
          #     if(is.null(select)) select = 0
          #     radioButtons(inputId = "NAbv", label = NULL, selected = select,
          #                  choices = c("set NAs to 1 / TRUE" = 1, "set NAs to 0 / FALSE" = 0))
          #   })
          #   
          #   ui[[5]] = renderUI({
          #     value = rv$min_seq_length
          #     if(is.null(value)) value = 1
          #     numericInput(inputId = "minSeqLength", label = "minimum sequence length (rows):", value = value,
          #                  min = 1, step = 1, width = '100%')
          #   })
          #     
          #   ui
          # }),
          
          hr(),
          renderUI({
            pf = input$parsingFactor
            ui = list()
            if(length(pf) != 0){
              if(pf != "select"){
                ui[["button"]] = actionButton(inputId = "excbutton", label = "find sequences", width = '100%')
              }
            }
            
            ui
          }), 
          br(),
          fluidRow(
            column(
              width = 7,
              actionButton(inputId = "saveButton2", label = "save progress", 
                           style = rv$blue_button_style, icon = icon("save"))
            ),
            column(
              width = 5,
              renderUI({
                if(is.null(rv$sequence_coordinates)) return()
                actionButton(inputId = "seqNext", label = "next", 
                             style = rv$blue_button_style, icon = icon("step-forward"))
              })
              
            )
          )
        ),
        mainPanel(
          width = 9,
          tabsetPanel(
            id = "exctabset",
            makeDataTablesTab(input, rv, "s1_expandfile", "s1_from", "s1_to", "s1_refresh"),
            # tabPanel(
            #   title = "General",
            #   renderUI({
            #     num_sequences = nrow(rv$sequence_coordinates)
            #     if(num_sequences > 0)
            #     {
            #       h4(paste(num_sequences, "sequences found"))
            #     }
            #   }),
            #   renderUI({
            #     discarded_seq = rv$discarded_seq_below_min
            #     if(is.null(discarded_seq)) return()
            #     if(discarded_seq == 0) return()
            #     h6(paste("discarded", discarded_seq, "sequences below minimum length"))
            #   }),
            #   
            #   renderTable({
            #     sequences_per_file = rv$sequences_per_file
            #     if(is.null(sequences_per_file)) return()
            #     
            #     filenames = names(rv$inputdata)
            #     general_table = cbind(filenames, sequences_per_file)
            #     colnames(general_table) = c("file", "sequences found")
            #     general_table
            #   })
            # ),
            tabPanel(
              title = 'Summary',
              renderUI({
                all_counts = rv$sequence_counts
                if(is.null(all_counts)) return()
                total_seq = 0
                total_disc_min = 0
                total_disc_filter = 0
                table_frame = cbind()
                string = ''
                #loop through landmark sets
                for(i in 1:length(all_counts))
                {
                  set_counts = all_counts[[i]]
                  seqs = set_counts$total
                  disc_min = sum(set_counts$discarded_min)
                  disc_filter = sum(set_counts$discarded_filter)
                  
                  total_seq = total_seq + sum(seqs)
                  total_disc_min = total_disc_min + disc_min
                  total_disc_filter = total_disc_filter + disc_filter
                  
                  table_frame = cbind(table_frame, seqs)
                  
                  set_string = paste('<li>', paste('<h5>landmark set', i, '</h5>'), 
                                     '<ul>',
                                     '<li> total:', paste(sum(seqs)), '</li>',
                                     '<li> discarded below min:', disc_min, '</li>',
                                     '<li> discarded by filtering:', disc_filter, '</li>',
                                     '</ul>',
                                     '</li>')
                  string = paste(string, set_string)
                  #string = paste(string, 'set', i, ': total: ', sum(seqs), ', min', disc_min, ', filter: ', disc_filter)
                }
                string = paste('<ul>', string, '</ul>')
                
                filenames = names(rv$inputdata)
                colnames(table_frame) = paste('landmark set', 1:ncol(table_frame))
                table_frame = cbind('file' = filenames, table_frame)
                
                #HTML(string)
                ui = list()
                ui[['total']] = h4(paste(paste(total_seq, 'sequences found')))
                ui[['min']] = h6(paste('discarded', total_disc_min, 'sequences below minimum length'))
                ui[['filter']] = h6(paste('discarded', total_disc_filter, 'sequences by filtering'))
                ui[['sets']] = HTML(string)
                ui[['table']] = datatable({table_frame})
                ui
              })
              
            ),
            
            #CONTROLS FOR SELECTING SEQUENCES TO VIEW IN 3D
            #########################################################
            #########################################################
            tabPanel(
              title = "View",
              renderUI({
                sequences = rv$sequence_coordinates
                if(is.null(sequences)) return()
                
                num_files = length(rv$inputdata)
                sequence_meta_names = rep(NA, num_files)
                file_choices = 1:num_files
                
                for(f in file_choices)
                {
                  file_block = sequences[sequences$file == f,]
                  first_name = rownames(file_block)[1]
                  # meta_string = unlist(strsplit(first_name, split = "~"))[1]
                  # sequence_meta_names[f] = meta_string
                  meta_string = unlist(strsplit(first_name, split = ';'))
                  extras = grep('landmarkSet=|coords=|order=', meta_string)
                  meta_string = meta_string[-extras]
                  meta_string = paste(meta_string, collapse = ';')
                  sequence_meta_names[f] = meta_string
                }
                sequence_meta_names = paste(file_choices, sequence_meta_names, sep = ") ")
                names(file_choices) = sequence_meta_names
                
                fluid_rows = list()
                fluid_rows[[1]] = fluidRow(
                  #select file
                  column(
                    width = 12,
                    selectInput(inputId = "viewFile3D", label = "file:", choices = file_choices, width = '100%')
                  )
                  #select sequence within file
                  # column(
                  #   width = 3,
                  #   renderUI({
                  #     view_file = as.numeric(input$viewFile3D)
                  #     file_block = sequences[sequences$file == view_file,]
                  #     cimars = rownames(file_block)
                  #     coord_string = unlist(strsplit(cimars, split = "~"))[c(FALSE,TRUE)]
                  #     seq_choices = 1:nrow(file_block)
                  #     names(seq_choices) = coord_string
                  #     selectInput(inputId = "viewSequence3D", label = "sequence:", choices = seq_choices, width = '100%')
                  #   })
                  # )
                )
                
                fluid_rows[[2]] = fluidRow(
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
                    names(sets) = setnames
                    
                    column(
                      width = 4,
                      selectInput(inputId = 'viewLandmarkSet3D', label = 'landmark set', choices = sets, width = '100%')
                    )
                    
                  }),
                  
                  renderUI({
                    view_file = as.numeric(input$viewFile3D)
                    view_set = input$viewLandmarkSet3D
                    sequence_list = rv$sequence_list
                    
                    start_stops = as.data.frame(sequence_list[[view_set]][[view_file]])
                    #c("file", "seq", "start", "stop")
                    choices = start_stops$seq
                    names(choices) = paste(choices, ') ', start_stops$start, '->', start_stops$stop, sep = '')
                    column(
                      width = 2, style = 'padding-left: 0px;',
                      selectInput(inputId = 'viewSequence3D', label = 'sequence', choices = choices, width = '100%')
                    )
                  }),
                  
                  renderUI({
                    
                    view_file = as.numeric(input$viewFile3D)
                    view_set = input$viewLandmarkSet3D
                    
                    sequence_list = rv$sequence_list
                    saved_landmark_values = rv$saved_landmark_inputs
                    sets = names(sequence_list)
                    setnames = rep(NA, length(sets))
                    is_nested = rep(FALSE, length(sets))
                    for(s in 1:length(sets))
                    {
                      from_col_id = paste('landmarkColumnFrom', sets[s], sep = '')
                      to_col_id = paste('landmarkColumnTo', sets[s], sep = '')
                      filter_id = paste('landmarkFilter', sets[s], sep = '')
                      from_col = saved_landmark_values[[from_col_id]]
                      to_col = saved_landmark_values[[to_col_id]]
                      filter = saved_landmark_values[[filter_id]]
                      
                      if(length(filter) > 0)
                      {
                        if(filter == view_set) is_nested[s] = TRUE
                        #chain the nested relationship backwards - 
                        #any set nested in viewset (no matter how deep) should be selectable
                        if(is_nested[which(sets == filter)])
                        {
                          is_nested[s] = TRUE
                        }
                        
                        # print('filter')
                        # print(filter)
                        # print('view set')
                        # print(view_set)
                        # print(is_nested)
                        # print(setnames)
                        # 
                        # print('which set')
                        # print(which(sets == filter))
                        # print(sets)
                      }
                      
                      setname = paste('set ', s, ' (', from_col, '->', to_col, ')', sep = '')
                      setnames[s] = setname
                    }
                    names(sets) = setnames
                    sets = sets[is_nested]
                    if(length(sets) == 0)
                    {
                      return(column(
                        width = 6,
                        div(
                          style = 'padding-top: 25px;',
                          h5(paste('no landmark sets are nested in set', view_set))
                        )
                        
                      ))
                    } else {
                      nested_ui = list()
                      nested_ui[['set']] = column(
                        width = 4,
                        selectInput(inputId = 'viewNestedLandmarkSet3D', 
                                    label = 'nested landmark set', choices = sets, width = '100%')
                      )
                      
                      nested_ui[['seq']] = renderUI({
                        view_nested_set = input$viewNestedLandmarkSet3D
                        view_outer_seq = as.numeric(input$viewSequence3D)
                        
                        outer_start_stops = as.data.frame(sequence_list[[view_set]][[view_file]])
                        inner_start_stops = as.data.frame(sequence_list[[view_nested_set]][[view_file]])
                        
                        outer_seq = outer_start_stops[view_outer_seq,]
                        start_after = inner_start_stops$start >= outer_seq$start
                        stop_before = inner_start_stops$stop <= outer_seq$stop
                        
                        nested = start_after & stop_before
                        if(sum(nested) == 0) return(column(
                          width = 2,
                          div(
                            style = 'padding-top: 10px;',
                            h5(paste('no sequences nested in sequence', view_outer_seq))
                          )
                        ))
                        nested_seqs = inner_start_stops[nested,]
                        choices = nested_seqs$seq
                        names(choices) = paste(choices, ') ', nested_seqs$start, '->', nested_seqs$stop, sep = '')
                        
                        column(
                          width = 2,
                          selectInput('viewNestedSeq3D', label = 'nested sequence', choices = choices, width = '100%')
                        )
                      })
                      
                      return(nested_ui)
                    }
                      
                  })
                  
                  # renderUI({
                  #   view_nested_set = input$viewNestedLandmarkSet3D
                  #   if(is.null(view_nested_set)) return()
                  #   column(
                  #     width = 2,
                  #     selectInput('d', label = 'sequence', choices = 1:5, width = '100%')
                  #   )
                  # })
                  
                  
                )
                
                fluid_rows
              }),
              #########################################################
              #########################################################
              
              #TWO 3D SCATTER PLOTS - drawing functions are defined at the top of the file.
              #double click either plot to download a PDF
              #########################################################
              #########################################################
              fluidRow(
                column(
                  width = 6,
                  plotOutput(height = 500, "fileScatter3D", dblclick = dblclickOpts(id = "scatter3Ddblclick"))
                ),
                column(
                  width = 6,
                  plotOutput(height = 500, "sequenceScatter3D", dblclick = dblclickOpts(id = "sequence3Ddblclick"))
                )
              ),
              #########################################################
              #########################################################
              
              #PLOTTING AESTHETIC INPUTS
              #########################################################
              #########################################################
              fluidRow(
                column(
                  width = 3,
                  sliderInput(inputId = "theta", label = NULL, min = 0, max = 360, value = 45)
                ),
                column(
                  width = 3,
                  sliderInput(inputId = "phi", label = NULL, min = 0, max = 90, value = 20)
                ),
                column(
                  width = 3,
                  downloadButton(outputId = "fileScatter3DPDF", label = "download PDF (left)",
                                 style = rv$blue_button_style)
                ),
                column(
                  width = 3,
                  downloadButton(outputId = "sequenceScatter3DPDF", label = "download PDF (right)",
                                 style = rv$blue_button_style)
                )
              ),
              fluidRow(
                column(
                  width = 2,
                  selectInput(inputId = "rez", label = "resolution", 
                              choices = c("full", "high", "med", "low"), selected = "high")
                ),
                column(
                  width = 2,
                  renderUI({
                    backgrounds = c("f", "b", "b2", "g", "n")
                    names(backgrounds) = c("full", "back", "back / lines", "gray", "none")
                    selectInput(inputId = "scatterBoxType", label = "box type",
                                choices = backgrounds, selected = "b2")
                  })
                ),
                column(
                  width = 1,
                  numericInput(inputId = "scatterLineWidth", label = "line", value = 3, min = 1, max = 8)
                ),
                column(
                  width = 2,
                  selectInput(inputId = "scatterColorType", label = "color", 
                              choices = c("main / highlight", "gradient", "velocity"), selected = "two-color")
                ),
                renderUI({
                  color_type = input$scatterColorType
                  if(is.null(color_type)) return()
                  
                  if(color_type == "main / highlight")
                  {
                    ui = list()
                    ui[["col1"]] =  column(
                      width = 2,
                      colourInput(inputId = "plotColor", label = "main color", value = "blue", palette = "square")
                    )
                    ui[["col2"]] = column(
                      width = 2,
                      colourInput(inputId = "highlightColor", label = "highlight", value = "orange", palette = "square")
                    )
                    ui
                  }
                  else if(color_type == "gradient")
                  {
                    ui = list()
                    ui[["choices"]] = column(
                      width = 2,
                      selectInput(inputId = "scatterColorGradient", label = "palette",
                                  choices = c("rainbow", "magma", "viridis", "two-color"))
                    )
                    ui[["colors"]] = renderUI({
                      if(input$scatterColorGradient == "two-color")
                      {
                        colui = list()
                        colui[["col1"]] =  column(
                          width = 1,
                          colourInput(inputId = "color1", label = "color 1", value = "red", palette = "square")
                        )
                        colui[["col2"]] = column(
                          width = 1,
                          colourInput(inputId = "color2", label = "color 2", value = "blue", palette = "square")
                        )
                        colui
                      }
                    })
                    ui
                  }
                  else if(color_type == "velocity")
                  {
                    ui = list()
                    ui[["slow"]] = column(
                      width = 2,
                      colourInput(inputId = "slowColor", label = "slow", value = "blue", palette = "square")
                    )
                    ui[["fast"]] = column(
                      width = 2,
                      colourInput(inputId = "fastColor", label = "fast", value = "red", palette = "square")
                    )
                    ui
                  }
                })
              ),
              fluidRow(
                br(),br(),br(),br(),br(),br(),br(),br()
              )
              #########################################################
              
              # fluidRow(
              #   column(
              #     3,
              #     downloadButton(outputId = "seq_phase_3dplot", label = "download PDF",
              #                    style = "background-color: DodgerBlue; border-color: DodgerBlue; color: white; width:100%;")
              #   )
              # ),
              # br(), br()
              # downloadButton(outputId = "seq_phase_3dplot", label = "download PDF",
              #                style = "background-color: DodgerBlue; border-color: DodgerBlue; color: white; width:25%;")
            )
          )
        )
      )
    }
  })
}