empirical_entropy = function(x){
  h = hist(x, plot = FALSE)
  distr = h$counts
  Entropy(distr)
  #another possible method:
  #https://stats.stackexchange.com/questions/197499/what-is-the-best-way-to-decide-bin-size-for-computing-entropy-or-mutual-informat
}
###### DEFINES FUNCTIONS USED FOR BUILDING PHENOVECTORS
#simple base R functions need wrappers so that all functions take the same arguments
#most functions return a single value - 
#categorical functions return a vector with a value corresponding to each factor / class
measureMean = function(x, rv){ mean(as.numeric(x)) }
measureMedian = function(x, rv){ median(as.numeric(x))}
measureMin = function(x,rv){ min(as.numeric(x))}
measureMax = function(x,rv){ max(as.numeric(x))}
measureRange = function(x, rv){
  max(as.numeric(x)) - min(as.numeric(x))
}
measureSd = function(x,rv){ sd(as.numeric(x))}
measureTrimedMean = function(x,rv){
  mean(as.numeric(x), trim = 0.1)
}
measureMad = function(x,rv){ mad(as.numeric(x))}
measureSkew = function(x,rv){ skew(as.numeric(x))}
measureKurt = function(x,rv){ kurtosis(as.numeric(x))}
measureStdError = function(x,rv){
  sd(as.numeric(x)) / sqrt(length(x))
}
measureEntropy = function(x,rv){ empirical_entropy(as.numeric(x))}
measureN = function(x,rv){ length(x)}
measureSum = function(x,rv){ sum(as.numeric(x))}
measureMode = function(x,rv){
  Mode(x)[1]
}

# ops[["logical / categorical"]] = c("percent.true", "percent.false", "count.visits", "count.trans",
#                                    "count.runs", "count.runs", "avg.run.length", "min.run.length", "max.run.length")
percentTrue = function(x,rv){
  levs = rv$levs
  len = length(x)
  res = c()
  for(l in 1:length(levs)){
    fact = levs[l]
    t = which(x == fact)
    perc = length(t) / len
    res = c(res, perc)
  }
  return(res)
}

countVisits = function(x, rv){
  levs = rv$levs
  res = c()
  for(l in 1:length(levs)){
    fact = levs[l]
    t = as.numeric(x == fact)
    t = c(0, t)
    dif = diff(t)
    visits = which(dif == 1)
    visits = length(visits)
    res = c(res, visits)
  }
  return(res)
}

countTrans = function(x, rv){
  if(!is.numeric(x)){
    count = 0
    if(length(x) > 1){
      for(i in 2:length(x)){
        if(x[i] != x[i-1]){
          count = count + 1
        }
      }
    }
    return(count)
  }
  dif = diff(x)
  length(which(dif != 0))
}

avgRunLength = function(x, rv){
  
  rl = rle(x)
  lens = rl$lengths
  vals = rl$values
  
  levs = rv$levs
  res = c()
  for(l in 1:length(levs)){
    
    fact = levs[l]
    factlens = lens[vals == fact]
    res = c(res, mean(factlens))
  }
  return(res)
}

minRunLength = function(x, rv){
  rl = rle(x)
  lens = rl$lengths
  vals = rl$values
  
  levs = rv$levs
  res = c()
  for(l in 1:length(levs)){
    
    fact = levs[l]
    factlens = lens[vals == fact]
    res = c(res, min(factlens))
  }
  return(res)
}

maxRunLength = function(x, rv){
  rl = rle(x)
  lens = rl$lengths
  vals = rl$values
  
  levs = rv$levs
  res = c()
  for(l in 1:length(levs)){
    
    fact = levs[l]
    factlens = lens[vals == fact]
    res = c(res, max(factlens))
  }
  return(res)
}




