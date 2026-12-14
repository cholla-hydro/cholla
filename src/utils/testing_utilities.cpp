/*!
 * \file testing_utilites.cpp
 * \author Robert 'Bob' Caddy (rvc@pitt.edu)
 * \brief Implementation file for various testing related utility functions
 *
 */

// STL includes
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

// External Includes
#include <gtest/gtest.h>  // Include GoogleTest and related libraries/headers

// Local includes
#include "../utils/testing_utilities.h"  // Include the header file

namespace testing_utilities
{
// =========================================================================
int64_t ulpsDistanceDbl(double const &a, double const &b)
{
  // Save work if the floats are equal.
  // Also handles +0 == -0
  if (a == b) {
    return 0;
  }

  const auto maxInt = std::numeric_limits<int64_t>::max();

  // If either one is NaN then they are not equal, max distance.
  if (std::isnan(a) || std::isnan(b)) {
    return maxInt;
  }

  // If one's infinite and they're not equal, max distance.
  if (std::isinf(a) || std::isinf(b)) {
    return maxInt;
  }

  int64_t ia, ib;
  std::memcpy(&ia, &a, sizeof(double));
  std::memcpy(&ib, &b, sizeof(double));

  // Don't compare differently-signed floats.
  if ((ia < 0) != (ib < 0)) {
    return maxInt;
  }

  // Return the absolute value of the distance in ULPs.
  int64_t distance = ia - ib;
  if (distance < 0) {
    distance = -distance;
  }

  return distance;
}
// =========================================================================

// =========================================================================
bool nearlyEqualDbl(double const &a, double const &b, double &absoluteDiff, int64_t &ulpsDiff,
                    double const &fixedEpsilon,  // = 1E-14 by default
                    int64_t const &ulpsEpsilon)  // = 4 by default
{
  // Compute differences
  ulpsDiff     = ulpsDistanceDbl(a, b);
  absoluteDiff = std::abs(a - b);

  // Perform the ULP check which is for numbers far from zero and perform the absolute check which is for numbers near
  // zero
  return ulpsDiff <= ulpsEpsilon or absoluteDiff <= fixedEpsilon;
}
// =========================================================================

void wrapperEqual(int i, int j, int k, std::string const &dataSetName, double test_value, double fid_value,
                  double fixedEpsilon = 5.0E-12)
{
  std::string outString;
  outString += dataSetName;
  outString += " dataset at [";
  outString += std::to_string(i);
  outString += ",";
  outString += std::to_string(j);
  outString += ",";
  outString += std::to_string(k);
  outString += "]";

  ASSERT_NO_FATAL_FAILURE(Check_Results<1>(fid_value, test_value, outString, fixedEpsilon));
}

}  // namespace testing_utilities
