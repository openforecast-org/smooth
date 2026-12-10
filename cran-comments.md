---
title: "Cran Comments"
author: "Ivan Svetunkov"
date: "10 December 2026"
output: html_document
---

## Update

This is a feature release: it adds `tbats()`, a TBATS model in the ADAM framework, and fixes a number of bugs (see NEWS). It requires greybox (>= 2.0.12), which is now on CRAN.


## Version
This is ``smooth`` package, v4.6.0


## Test environments
* local Ubuntu, R 4.3.3
* rhub v2

## R CMD check results
checking installed package size ... NOTE
    installed size is 24.1Mb
    sub-directories of 1Mb or more:
      R      1.5Mb
      doc    3.6Mb
      libs  18.3Mb
0 errors | 0 warnings | 1 note

The size comes from the compiled C++ code.

## R-hub
Status OK (0 errors | 0 warnings | 0 notes) for:

- Linux, R-devel (2026-12-09 r91045)
- Windows, R-devel (2026-12-09 r91045 ucrt)
- macOS arm64, R-devel (2026-12-06 r91035)

## Downstream dependencies
I have run R CMD check on the reverse dependencies of smooth with the current CRAN version and with this one: greybox, lablaster, legion, MAPA, mlr3forecast and muse.
No new ERRORs or WARNINGs found.
