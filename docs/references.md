# References

Every module names its sources under "References" in its documentation; the full entries are here. [models.md](models.md) shows
which source stands behind which effect.

How this list is kept:

* Every entry with a DOI is compared with the records of Crossref by `python docs/check_references.py` (authors, year, title). Documents without a DOI
  were opened at their publisher; the address is given.
* The year is that of the printed volume. Crossref sometimes has the year of the online publication, one year earlier.
* `tests/test_docs.py` fails if a module cites something that is not listed here.

## Standards and interface documents

* Galileo OS SIS ICD (2023) European GNSS (Galileo) Open Service Signal-In-Space Interface Control Document, Issue 2.1, November 2023. <https://www.gsc-europa.eu/sites/default/files/sites/all/files/Galileo_OS_SIS_ICD_v2.1.pdf>
* Hilla S (2016) The Extended Standard Product 3 Orbit Format (SP3-d). National Geodetic Survey, NOAA. <https://files.igs.org/pub/data/format/sp3d.pdf>
* IS-GPS-200N (2022) NAVSTAR GPS Space Segment/Navigation User Segment Interfaces, 1 August 2022. <https://www.gps.gov/sites/default/files/2025-07/IS-GPS-200N.pdf>
* Kouba J, Mireault Y (1998) New IGS ERP Format (version 2). IGS Electronic Mail 1943, 10 July 1998. <https://files.igs.org/pub/data/format/erp.txt>
* Petit G, Luzum B (eds) (2010) IERS Conventions (2010). IERS Technical Note 36, Verlag des Bundesamts für Kartographie und Geodäsie, Frankfurt am Main. <https://www.iers.org/iers/en/publications/technicalnotes/tn36>
* Ray J, Gurtner W (2006) RINEX Extensions to Handle Clock Information, Version 3.00, 14 November 2006. <https://files.igs.org/pub/data/format/rinex_clock300.txt>
* Romero I (ed) (2020) RINEX: The Receiver Independent Exchange Format, Version 3.05. IGS/RTCM RINEX WG. <https://files.igs.org/pub/data/format/rinex305.pdf>
* Rothacher M, Schmid R (2010) ANTEX: The Antenna Exchange Format, Version 1.4. <https://files.igs.org/pub/data/format/antex14.txt>
* Schaer S (2018) SINEX_BIAS - Solution (Software/technique) INdependent EXchange Format for GNSS Biases, Version 1.00. swisstopo/AIUB. <https://files.igs.org/pub/data/format/sinex_bias_100.pdf>
* Schaer S, Gurtner W, Feltens J (1998) IONEX: The IONosphere Map EXchange Format Version 1. Proc. IGS Analysis Center Workshop, ESA/ESOC, Darmstadt, February 9-11, 1998, 233-247. <https://files.igs.org/pub/data/format/ionex1.pdf>

## Books, papers and reports

* Brown RG, Hwang PYC (1997) Introduction to Random Signals and Applied Kalman Filtering, 3rd edn. Wiley. Not consulted itself; cited by Wang et al. (2020)
* Carpenter JR, D'Souza CN (2025) Navigation Filter Best Practices, 2nd edn. NASA. <https://ntrs.nasa.gov/citations/20250002787>
* Dach R, Schaer S, Arnold D, Brockmann E, Kalarus M, Kobel C, Lasser M, Stebler P, Jäggi A (2026) CODE final product series for the IGS. Astronomical Institute, University of Bern. <https://doi.org/10.48620/97773> (registered with DataCite)
* Davis JL, Herring TA, Shapiro II, Rogers AEE, Elgered G (1985) Geodesy by radio interferometry: Effects of atmospheric modeling errors on estimates of baseline length. Radio Science 20(6):1593-1607. doi:10.1029/RS020i006p01593
* de Boor C (1978) A Practical Guide to Splines. Applied Mathematical Sciences 27, Springer. doi:10.1007/978-1-4612-6333-3
* Gelb A (ed) (1974) Applied Optimal Estimation. MIT Press, Cambridge, Massachusetts. ISBN 978-0-262-57048-0
* Griffiths J, Choi K (2012) IGS Classic Products, Status and Towards the Future. 2012 IGS Workshop, 23 July 2012, Opening Plenary Session. <https://geodesy.noaa.gov/web/science_edu/presentations_library/files/griffiths-classic_prods.pdf>
* Groves PD (2013) Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems, 2nd edn. Artech House, Boston. ISBN 978-1-60807-005-3
* Harris CR, et al. (2020) Array programming with NumPy. Nature 585:357-362. doi:10.1038/s41586-020-2649-2
* Hauschild A (2017) Basic Observation Equations. In: Teunissen PJG, Montenbruck O (eds) Springer Handbook of Global Navigation Satellite Systems, 561-582. doi:10.1007/978-3-319-42928-1_19
* Klobuchar JA (1987) Ionospheric Time-Delay Algorithm for Single-Frequency GPS Users. IEEE Transactions on Aerospace and Electronic Systems AES-23(3):325-331. doi:10.1109/TAES.1987.310829
* Kouba J (2015) A Guide to Using International GNSS Service (IGS) Products. Natural Resources Canada, Ottawa. <https://files.igs.org/pub/resource/pubs/UsingIGSProductsVer21_cor.pdf>
* Landskron D, Böhm J (2018a) VMF3/GPT3: refined discrete and empirical troposphere mapping functions. Journal of Geodesy 92(4):349-360. doi:10.1007/s00190-017-1066-2
* Landskron D, Böhm J (2018b) Refined discrete and empirical horizontal gradients in VLBI analysis. Journal of Geodesy 92(12):1387-1399. doi:10.1007/s00190-018-1127-1
* Loyer S, Banville S, Geng J, Strasser S (2021) Exchanging satellite attitude quaternions for improved GNSS data processing consistency. Advances in Space Research 68(6):2441-2452. doi:10.1016/j.asr.2021.04.049
* Montenbruck O, Schmid R, Mercier F, Steigenberger P, Noll C, Fatkulin R, Kogure S, Ganeshan AS (2015) GNSS satellite geometry and attitude models. Advances in Space Research 56(6):1015-1029. doi:10.1016/j.asr.2015.06.019
* Niell AE (1996) Global mapping functions for the atmosphere delay at radio wavelengths. Journal of Geophysical Research: Solid Earth 101(B2):3227-3246. doi:10.1029/95JB03048
* O'Neill ME (2014) PCG: A Family of Simple Fast Space-Efficient Statistically Good Algorithms for Random Number Generation. Harvey Mudd College, HMC-CS-2014-0905. <https://www.pcg-random.org/paper.html>
* Odijk D (2017) Positioning Model. In: Teunissen PJG, Montenbruck O (eds) Springer Handbook of Global Navigation Satellite Systems, 605-638. doi:10.1007/978-3-319-42928-1_21
* Saastamoinen J (1972) Atmospheric Correction for the Troposphere and Stratosphere in Radio Ranging Satellites. In: Henriksen SW, Mancini A, Chovitz BH (eds) The Use of Artificial Satellites for Geodesy, Geophysical Monograph Series 15, 247-251. doi:10.1029/GM015p0247
* Schaer S, Villiger A, Arnold D, Dach R, Prange L, Jäggi A (2021) The CODE ambiguity-fixed clock and phase bias analysis products: generation, properties, and performance. Journal of Geodesy 95:81. doi:10.1007/s00190-021-01521-9
* Schmid R, Dach R, Collilieux X, Jäggi A, Schmitz M, Dilssner F (2016) Absolute IGS antenna phase center model igs08.atx: status and potential improvements. Journal of Geodesy 90(4):343-364. doi:10.1007/s00190-015-0876-3
* Takasu T (2013) RTKLIB ver. 2.4.2 Manual, April 29, 2013. <https://github.com/tomojitakasu/RTKLIB/blob/master/doc/manual_2.4.2.pdf>
* Wang T, Yao Z, Lu M (2020) Mesh topology based clock synchronization technique for pseudolite systems. NAVIGATION 67(3):619-632. doi:10.1002/navi.383
* Wanninger L (2012) Carrier-phase inter-frequency biases of GLONASS receivers. Journal of Geodesy 86(2):139-148. doi:10.1007/s00190-011-0502-y
* Wu JT, Wu SC, Hajj GA, Bertiger WI, Lichten SM (1993) Effects of antenna orientation on GPS carrier phase. manuscripta geodaetica 18(2):91-98. doi:10.1007/BF03655303
* Zucca C, Tavella P (2005) The clock model and its relationship with the Allan and related variances. IEEE Transactions on Ultrasonics, Ferroelectrics and Frequency Control 52(2):289-296. doi:10.1109/TUFFC.2005.1406554

## Software and data

* pygnsslab: orbits, atmosphere models, file formats and all positioning engines. <https://github.com/PyGnssLab/pygnsslab>
* RTKLIB 2.4.3: independent solutions in the tests. <https://github.com/tomojitakasu/RTKLIB>
* Files in `tests/data`: see the [README there](../tests/data/README.md)
