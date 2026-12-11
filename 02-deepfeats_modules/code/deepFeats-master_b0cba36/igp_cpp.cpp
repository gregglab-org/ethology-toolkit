#include <Rcpp.h>
using namespace Rcpp;

// This is a simple example of exporting a C++ function to R. You can
// source this function into an R session using the Rcpp::sourceCpp 
// function (or via the Source button on the editor toolbar). Learn
// more about Rcpp at:
//
//   http://www.rcpp.org/
//   http://adv-r.had.co.nz/Rcpp.html
//   http://gallery.rcpp.org/
//

// [[Rcpp::export]]
NumericMatrix squared_dist_between_cols(NumericMatrix& x, NumericMatrix& y)
{
  NumericMatrix ret(x.ncol(), y.ncol());
  //for each observation in x
  for(int c = 0; c < x.ncol(); c ++)
  {
    //for each observation in y
    for(int r = 0; r < y.ncol(); r ++)
    {
      //compute distance
      double sum = 0;
      for(int i = 0; i < x.rows(); i ++)
      {
        double dif =  x(i, c) - y(i, r);
        sum += dif*dif;
      }
      //assign observations of x into the rows of ret
      ret(c,r) = sum;//std::sqrt(sum);
    }
  }
  return ret;
}


// [[Rcpp::export]]
NumericMatrix IGP_with_distance_cpp(NumericMatrix& data, NumericMatrix& centroids, NumericVector& nearest_neighbors)
{
  //row 1 is class, row 2 is IGP, row 3 is size
  //class is longer (number of observations) than other two rows (number of clusters)
  NumericMatrix result(3, data.ncol());
  
  //measure the distance between each obesrvation and each centroid
  NumericMatrix distToCentroids = squared_dist_between_cols(data, centroids);
  //for each observation, find the closest centroid and classify it
  for(int obs = 0; obs < distToCentroids.nrow(); obs ++)
  {
    //does the same as which.min(distToCentroids[obs,])
    double min = 10000000;
    int which = 0;
    for(int cent = 0; cent < distToCentroids.ncol(); cent ++)
    {
      double d = distToCentroids(obs, cent);
      if(d < min)
      {
        min = d;
        which = cent;
      }
    }
    
    //classify the observation
    result(0, obs) = which + 1; //plus 1 to match R indexing
    //also initialize IGP and Size
    result(1, obs) = 0;
    result(2, obs) = 0;
  }

  //a row for each centroid which counts how many times a nearest neighbor was assigned to all other centroids.
  //the same-assignments will be on the diagonal
  NumericMatrix classification(centroids.ncol(), centroids.ncol());
  //initialize with zero
  for(int i = 0; i < centroids.ncol()*centroids.ncol(); i ++)
  {
    classification[i] = 0;
  }
  //for each observation
  for(int obs = 0; obs < nearest_neighbors.length(); obs ++)
  {
    int neighbor = nearest_neighbors[obs];
    //classifications are in the first row of result
    int class_of_obs = result(0, obs) - 1; //minus 1 to return to c++ zero indexing
    int class_of_neighbor = result(0, neighbor) - 1;
    //count
    classification(class_of_obs, class_of_neighbor) ++;
  }
  
  //compute cluster size and store it in the thirt row of result
  //use cluster size to compute IGP and store it in the second row of result
  for(int cent = 0; cent < classification.nrow(); cent ++)
  {
    int sum = 0;
    for(int i = 0; i < classification.ncol(); i ++)
    {
      sum += classification(cent, i);
    }
    double igp = classification(cent, cent) / (double)sum;
    result(1, cent) = igp; //'IGP'
    result(2, cent) = sum; //'Size'
  }
  
  return result;
}


// You can include R code blocks in C++ files processed with sourceCpp
// (useful for testing and development). The R code will be automatically 
// run after the compilation.
//

/*** R
*/
