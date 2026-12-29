# References

Every module names its sources under "References" in its documentation; the full entries are here. [models.md](models.md) shows
which source stands behind which effect.

How this list is kept:

* Every entry with a DOI is compared with the records of Crossref by `python docs/check_references.py` (authors, year, title). Documents without a DOI
  were opened at their publisher; the address is given.
* The year is that of the printed volume. Crossref sometimes has the year of the online publication, one year earlier.
* Not every paper could be opened in full. Where a formula was not read in the paper itself, it was derived or is quoted by an open document; the last column of
  [models.md](models.md) names the check that it passes.
* `tests/test_docs.py` fails if a module cites something that is not listed here.

## Standards and interface documents

* ARAIM TSG (2019) Reference Airborne Algorithm Description Document, version 3.1, 20 June 2019. Working Group C, Advanced RAIM Technical Subgroup. <https://web.stanford.edu/group/scpnt/gpslab/website_files/maast/ARAIM_TSG_Reference_ADD_v3.1.pdf>
* European Union (2016) European GNSS (Galileo) Open Service: Ionospheric Correction Algorithm for Galileo Single Frequency Users, Issue 1.2, September 2016. <https://www.gsc-europa.eu/sites/default/files/sites/all/files/Galileo_Ionospheric_Model.pdf>
* EUSPA (2026) Galileo Satellite Metadata, section 3, attitude law. European Union Agency for the Space Programme, European GNSS Service Centre, read on 29 December 2026. <https://www.gsc-europa.eu/support-to-developers/galileo-satellite-metadata>
* Galileo HAS SIS ICD (2022) Galileo High Accuracy Service Signal-In-Space Interface Control Document, Issue 1.0, May 2022. <https://www.gsc-europa.eu/sites/default/files/sites/all/files/Galileo_HAS_SIS_ICD_v1.0.pdf>
* Galileo OS SIS ICD (2023) European GNSS (Galileo) Open Service Signal-In-Space Interface Control Document, Issue 2.1, November 2023. <https://www.gsc-europa.eu/sites/default/files/sites/all/files/Galileo_OS_SIS_ICD_v2.1.pdf>
* Hilla S (2016) The Extended Standard Product 3 Orbit Format (SP3-d). National Geodetic Survey, NOAA. <https://files.igs.org/pub/data/format/sp3d.pdf>
* IGS SSR (2020) IGS State Space Representation (SSR) Format, Version 1.00, October 5, 2020. International GNSS Service. <https://files.igs.org/pub/data/format/igs_ssr_v1.pdf>
* ION GNSS SDR Metadata Standard (2020) Global Navigation Satellite Systems Software Defined Radio Sampled Data Metadata Standard, revision 1.0, 21 January 2020. Institute of Navigation. <https://sdr.ion.org/ION_MetadataStd_V1.0.pdf>
* IS-GPS-200N (2022) NAVSTAR GPS Space Segment/Navigation User Segment Interfaces, 1 August 2022. <https://www.gps.gov/sites/default/files/2025-07/IS-GPS-200N.pdf>
* IS-GPS-705J (2022) NAVSTAR GPS Space Segment/User Segment L5 Interfaces, 1 August 2022. <https://www.gps.gov/sites/default/files/2025-07/IS-GPS-705J.pdf>
* ITU-R M.1831 (2015) A coordination methodology for RNSS inter-system interference estimation. Recommendation ITU-R M.1831-1, September 2015. <https://www.itu.int/rec/R-REC-M.1831-1-201509-I>
* ITU-R P.2040 (2021) Effects of building materials and structures on radiowave propagation above about 100 MHz. Recommendation ITU-R P.2040-2, September 2021. <https://www.itu.int/rec/R-REC-P.2040-2-202109-S>
* ITU-R P.526 (2019) Propagation by diffraction. Recommendation ITU-R P.526-15, October 2019. <https://www.itu.int/rec/R-REC-P.526-15-201910-S>
* ITU-R P.527 (2021) Electrical characteristics of the surface of the Earth. Recommendation ITU-R P.527-6, September 2021. <https://www.itu.int/rec/R-REC-P.527-6-202109-S>
* ITU-R P.681 (2019) Propagation data required for the design systems in the land mobile-satellite service. Recommendation ITU-R P.681-11, August 2019. <https://www.itu.int/rec/R-REC-P.681-11-201908-I>
* ITU-R P.833 (2021) Attenuation in vegetation. Recommendation ITU-R P.833-10, September 2021. <https://www.itu.int/rec/R-REC-P.833-10-202109-I>
* Kouba J, Mireault Y (1998) New IGS ERP Format (version 2). IGS Electronic Mail 1943, 10 July 1998. <https://files.igs.org/pub/data/format/erp.txt>
* Petit G, Luzum B (eds) (2010) IERS Conventions (2010). IERS Technical Note 36, Verlag des Bundesamts für Kartographie und Geodäsie, Frankfurt am Main. <https://www.iers.org/iers/en/publications/technicalnotes/tn36>
* Ray J, Gurtner W (2006) RINEX Extensions to Handle Clock Information, Version 3.00, 14 November 2006. <https://files.igs.org/pub/data/format/rinex_clock300.txt>
* Romero I (ed) (2020) RINEX: The Receiver Independent Exchange Format, Version 3.05. IGS/RTCM RINEX WG. <https://files.igs.org/pub/data/format/rinex305.pdf>
* Rothacher M, Schmid R (2010) ANTEX: The Antenna Exchange Format, Version 1.4. <https://files.igs.org/pub/data/format/antex14.txt>
* Schaer S (2018) SINEX_BIAS - Solution (Software/technique) INdependent EXchange Format for GNSS Biases, Version 1.00. swisstopo/AIUB. <https://files.igs.org/pub/data/format/sinex_bias_100.pdf>
* Schaer S, Gurtner W, Feltens J (1998) IONEX: The IONosphere Map EXchange Format Version 1. Proc. IGS Analysis Center Workshop, ESA/ESOC, Darmstadt, February 9-11, 1998, 233-247. <https://files.igs.org/pub/data/format/ionex1.pdf>

## Books, papers and reports

* Abramowitz M, Stegun IA (eds) (1964) Handbook of Mathematical Functions. National Bureau of Standards, Applied Mathematics Series 55. Not consulted itself; the formulas were compared with SciPy
* Anderson DM, Tice AR (1972) Predicting unfrozen water contents in frozen soils from surface area measurements. Highway Research Record 393:12-18. Not consulted itself; the equation and its numbers are taken from Liu et al. (2025)
* Ashby N (2003) Relativity in the Global Positioning System. Living Reviews in Relativity 6:1. doi:10.12942/lrr-2003-1
* Bar-Shalom Y, Li XR, Kirubarajan T (2002) Estimation with Applications to Tracking and Navigation. Wiley. doi:10.1002/0471221279
* Bennett GG (1982) The Calculation of Astronomical Refraction in Marine Navigation. Journal of Navigation 35(2):255-259. doi:10.1017/S0373463300022037
* Betz JW, Kolodziejski KR (2009a) Generalized Theory of Code Tracking with an Early-Late Discriminator Part I: Lower Bound and Coherent Processing. IEEE Transactions on Aerospace and Electronic Systems 45(4):1538-1556. doi:10.1109/TAES.2009.5310316
* Betz JW, Kolodziejski KR (2009b) Generalized Theory of Code Tracking with an Early-Late Discriminator Part II: Noncoherent Processing and Numerical Results. IEEE Transactions on Aerospace and Electronic Systems 45(4):1557-1564. doi:10.1109/TAES.2009.5310317
* Braasch MS (2017) Multipath. In: Teunissen PJG, Montenbruck O (eds) Springer Handbook of Global Navigation Satellite Systems, 443-468. doi:10.1007/978-3-319-42928-1_15
* Brown RG, Hwang PYC (1997) Introduction to Random Signals and Applied Kalman Filtering, 3rd edn. Wiley. Not consulted itself; cited by Wang et al. (2020)
* Carpenter JR, D'Souza CN (2025) Navigation Filter Best Practices, 2nd edn. NASA. <https://ntrs.nasa.gov/citations/20250002787>
* Dach R, Schaer S, Arnold D, Brockmann E, Kalarus M, Kobel C, Lasser M, Stebler P, Jäggi A (2026) CODE final product series for the IGS. Astronomical Institute, University of Bern. <https://doi.org/10.48620/97773> (registered with DataCite)
* Davis JL, Herring TA, Shapiro II, Rogers AEE, Elgered G (1985) Geodesy by radio interferometry: Effects of atmospheric modeling errors on estimates of baseline length. Radio Science 20(6):1593-1607. doi:10.1029/RS020i006p01593
* de Boor C (1978) A Practical Guide to Splines. Applied Mathematical Sciences 27, Springer. doi:10.1007/978-1-4612-6333-3
* Eissfeller B, Won JH (2017) Receiver Architecture. In: Teunissen PJG, Montenbruck O (eds) Springer Handbook of Global Navigation Satellite Systems, 365-400. doi:10.1007/978-3-319-42928-1_13
* Estey LH, Meertens CM (1999) TEQC: The Multi-Purpose Toolkit for GPS/GLONASS Data. GPS Solutions 3(1):42-49. doi:10.1007/PL00012778
* Forthman S, Gluck M, Kurnaz FS (2026) Snow changes drought characterization but not drought predictability: a leakage-free multiscale study in Ohio. <https://arxiv.org/abs/2611.08903>
* Gao Y, Colliander A, Burgin MS, Walker JP, Dinnat E, Chae C, Cosh MH, Caldwell TG, Berg A, Martinez-Fernandez J, Seyfried M, Starks PJ, Bosch DD, McNairn H, Su Z, van der Velde R (2022) Multi-frequency radiometer-based soil moisture retrieval and algorithm parameterization using in situ sites. Remote Sensing of Environment 279:113113. doi:10.1016/j.rse.2022.113113
* Gelb A (ed) (1974) Applied Optimal Estimation. MIT Press, Cambridge, Massachusetts. ISBN 978-0-262-57048-0
* Georgiadou Y, Kleusberg A (1988) On carrier signal multipath effects in relative GPS positioning. manuscripta geodaetica 13(3):172-179. doi:10.1007/BF03655245
* Gouriéroux C, Monfort A, Renault E (1993) Indirect inference. Journal of Applied Econometrics 8(S1):S85-S118. doi:10.1002/jae.3950080507
* Grenier A, Lohan ES, Ometov A, Nurmi J (2023) Towards Smarter Positioning through Analyzing Raw GNSS and Multi-Sensor Data from Android Devices: A Dataset and an Open-Source Application. Electronics 12(23):4781. doi:10.3390/electronics12234781. Data: <https://doi.org/10.5281/zenodo.8340005>
* Griffiths J, Choi K (2012) IGS Classic Products, Status and Towards the Future. 2012 IGS Workshop, 23 July 2012, Opening Plenary Session. <https://geodesy.noaa.gov/web/science_edu/presentations_library/files/griffiths-classic_prods.pdf>
* Groves PD (2013) Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems, 2nd edn. Artech House, Boston. ISBN 978-1-60807-005-3
* Harris CR, et al. (2020) Array programming with NumPy. Nature 585:357-362. doi:10.1038/s41586-020-2649-2
* Hasselmann K, Barnett TP, Bouws E, Carlson H, Cartwright DE, Enke K, Ewing JA, Gienapp H, Hasselmann DE, Kruseman P, Meerburg A, Müller P, Olbers DJ, Richter K, Sell W, Walden H (1973) Measurements of wind-wave growth and swell decay during the Joint North Sea Wave Project (JONSWAP). Ergänzungsheft zur Deutschen Hydrographischen Zeitschrift, Reihe A(8), Nr. 12. The equations are taken from Williams et al. (2026)
* Hauschild A (2017a) Basic Observation Equations. In: Teunissen PJG, Montenbruck O (eds) Springer Handbook of Global Navigation Satellite Systems, 561-582. doi:10.1007/978-3-319-42928-1_19
* Hauschild A (2017b) Combinations of Observations. In: Teunissen PJG, Montenbruck O (eds) Springer Handbook of Global Navigation Satellite Systems, 583-604. doi:10.1007/978-3-319-42928-1_20
* Hernández-Pajares M, Juan JM, Sanz J (2006) Medium-scale traveling ionospheric disturbances affecting GPS measurements: Spatial and temporal analysis. Journal of Geophysical Research: Space Physics 111(A7), 2005JA011474. doi:10.1029/2005JA011474
* Humphreys TE, Psiaki ML, Hinks JC, O'Hanlon B, Kintner PM (2009) Simulating Ionosphere-Induced Scintillation for Testing GPS Receiver Phase Tracking Loops. IEEE Journal of Selected Topics in Signal Processing 3(4):707-715. doi:10.1109/JSTSP.2009.2024130
* Humphreys TE, Psiaki ML, Kintner PM (2010) Modeling the Effects of Ionospheric Scintillation on GPS Carrier Phase Tracking. IEEE Transactions on Aerospace and Electronic Systems 46(4):1624-1637. doi:10.1109/TAES.2010.5595583
* Hwang PA (2019) Variable spectral slope and nonequilibrium surface wave spectrum. <https://arxiv.org/abs/1906.07998>
* International GNSS Service (2024) antenna.gra, drawings of antennas with their dimensions. <https://files.igs.org/pub/station/general/antenna.gra>
* Jackson TJ, Schmugge TJ (1991) Vegetation effects on the microwave emission of soils. Remote Sensing of Environment 36(3):203-212. doi:10.1016/0034-4257(91)90057-D. Not consulted itself; cited by Gao et al. (2022)
* Kaplan ED, Hegarty CJ (eds) (2017) Understanding GPS/GNSS: Principles and Applications, 3rd edn. Artech House. ISBN 978-1-63081-058-0. Not consulted itself; standard source of the noise formulas of the loops
* Kasdin NJ (1995) Discrete simulation of colored noise and stochastic processes and 1/f/sup α/ power law noise generation. Proceedings of the IEEE 83(5):802-827. doi:10.1109/5.381848
* Kersten T, Schön S (2017) GPS code phase variations (CPV) for GNSS receiver antennas and their effect on geodetic parameters and ambiguity resolution. Journal of Geodesy 91(6):579-596. doi:10.1007/s00190-016-0984-8
* Klobuchar JA (1987) Ionospheric Time-Delay Algorithm for Single-Frequency GPS Users. IEEE Transactions on Aerospace and Electronic Systems AES-23(3):325-331. doi:10.1109/TAES.1987.310829
* Kouba J (2015) A Guide to Using International GNSS Service (IGS) Products. Natural Resources Canada, Ottawa. <https://files.igs.org/pub/resource/pubs/UsingIGSProductsVer21_cor.pdf>
* Landskron D, Böhm J (2018a) VMF3/GPT3: refined discrete and empirical troposphere mapping functions. Journal of Geodesy 92(4):349-360. doi:10.1007/s00190-017-1066-2
* Landskron D, Böhm J (2018b) Refined discrete and empirical horizontal gradients in VLBI analysis. Journal of Geodesy 92(12):1387-1399. doi:10.1007/s00190-018-1127-1
* Lebedev VV (1938) Growth of ice in Arctic rivers and seas as a function of negative air temperatures. Problemy Arktiki 5:9-25. Not consulted itself; the equation is taken from Onarheim et al. (2024)
* Liu M, Zhuang P, Fuentes R (2025) Data-driven ANN model for estimating unfrozen water content in the thermo-hydraulic simulation of frozen soils. <https://arxiv.org/abs/2508.01902>
* Loo C (1985) A statistical model for a land mobile satellite link. IEEE Transactions on Vehicular Technology 34(3):122-127. doi:10.1109/T-VT.1985.24048
* Loyer S, Banville S, Geng J, Strasser S (2021) Exchanging satellite attitude quaternions for improved GNSS data processing consistency. Advances in Space Research 68(6):2441-2452. doi:10.1016/j.asr.2021.04.049
* Mao A, Harrison CGA, Dixon TH (1999) Noise in GPS coordinate time series. Journal of Geophysical Research: Solid Earth 104(B2):2797-2816. doi:10.1029/1998JB900033
* Marut G (2022) RINEX files from low-cost GNSS receivers in Wrocław, Poland; January - March, 2021. Zenodo. doi:10.5281/zenodo.6488497
* McColl KA, Wang W, Peng B, Akbar R, Short Gianotti DJ, Lu H, Pan M, Entekhabi D (2017) Global characterization of surface soil moisture drydowns. Geophysical Research Letters 44(8):3682-3690. doi:10.1002/2017GL072819
* Meurer M, Antreich F (2017) Signals and Modulation. In: Teunissen PJG, Montenbruck O (eds) Springer Handbook of Global Navigation Satellite Systems, 91-119. doi:10.1007/978-3-319-42928-1_4
* Mocko DM, Sud YC (2000) Refinements to SSiB with an emphasis on snow-physics: evaluation and validation using GSWP and Valdai data. NASA Goddard Space Flight Center. <https://ntrs.nasa.gov/citations/20000085952>
* Montenbruck O, Gill E (2000) Satellite Orbits. Springer. doi:10.1007/978-3-642-58351-3
* Montenbruck O, Schmid R, Mercier F, Steigenberger P, Noll C, Fatkulin R, Kogure S, Ganeshan AS (2015) GNSS satellite geometry and attitude models. Advances in Space Research 56(6):1015-1029. doi:10.1016/j.asr.2015.06.019
* Niell AE (1996) Global mapping functions for the atmosphere delay at radio wavelengths. Journal of Geophysical Research: Solid Earth 101(B2):3227-3246. doi:10.1029/95JB03048
* Nievinski FG, Larson KM (2014a) An open source GPS multipath simulator in Matlab/Octave. GPS Solutions 18(3):473-481. doi:10.1007/s10291-014-0370-z
* Nievinski FG, Larson KM (2014b) Forward modeling of GPS multipath for near-surface reflectometry and positioning applications. GPS Solutions 18(2):309-322. doi:10.1007/s10291-013-0331-y
* Nilsson T, Haas R (2010) Impact of atmospheric turbulence on geodetic very long baseline interferometry. Journal of Geophysical Research: Solid Earth 115(B3), 2009JB006579. doi:10.1029/2009JB006579
* O'Neill ME (2014) PCG: A Family of Simple Fast Space-Efficient Statistically Good Algorithms for Random Number Generation. Harvey Mudd College, HMC-CS-2014-0905. <https://www.pcg-random.org/paper.html>
* Odijk D (2017) Positioning Model. In: Teunissen PJG, Montenbruck O (eds) Springer Handbook of Global Navigation Satellite Systems, 605-638. doi:10.1007/978-3-319-42928-1_21
* Olson DR (2021) A series approximation to the Kirchhoff integral for Gaussian and exponential roughness covariance functions. <https://arxiv.org/abs/2106.08287>
* Onarheim IH, Årthun M, Teigen SH, Eik KJ, Steele M (2024) Recent thickening of the Barents Sea ice cover. Geophysical Research Letters 51(10):e2024GL108225. doi:10.1029/2024GL108225
* Pavlis NK, Holmes SA, Kenyon SC, Factor JK (2012) The development and evaluation of the Earth Gravitational Model 2008 (EGM2008). Journal of Geophysical Research: Solid Earth 117(B4), 2011JB008916. doi:10.1029/2011JB008916
* Picone JM, Hedin AE, Drob DP, Aikin AC (2002) NRLMSISE-00 empirical model of the atmosphere: Statistical comparisons and scientific issues. Journal of Geophysical Research: Space Physics 107(A12), 1468, 2002JA009430. doi:10.1029/2002JA009430
* Pierson WJ, Moskowitz L (1964) A proposed spectral form for fully developed wind seas based on the similarity theory of S. A. Kitaigorodskii. Journal of Geophysical Research 69(24):5181-5190. doi:10.1029/JZ069i024p05181
* Porras Sánchez D, Pisonero Berges C (2006) The EGNOS SBAS Message Format Explained. Navipedia. <https://gssc.esa.int/navipedia/index.php/The_EGNOS_SBAS_Message_Format_Explained>
* Prieto-Cerdeira R, Perez-Fontan F, Burzigotti P, Bolea-Alamañac A, Sanchez-Lago I (2010) Versatile two-state land mobile satellite channel model with first application to DVB-SH analysis. International Journal of Satellite Communications and Networking 28(5-6):291-315. doi:10.1002/sat.964
* Psiaki ML, Humphreys TE (2016) GNSS Spoofing and Detection. Proceedings of the IEEE 104(6):1258-1270. doi:10.1109/JPROC.2016.2526658. Not consulted itself; standard overview
* Pullen S, Park YS, Enge P (2009) Impact and mitigation of ionospheric anomalies on ground-based augmentation of GNSS. Radio Science 44(1), 2008RS004084. doi:10.1029/2008RS004084
* Rao SM, Wilton DR, Glisson AW (1982) Electromagnetic scattering by surfaces of arbitrary shape. IEEE Transactions on Antennas and Propagation 30(3):409-418. doi:10.1109/TAP.1982.1142818. Not consulted itself; the method is in every textbook on the method of moments
* Roesler C, Larson KM (2018) Software tools for GNSS interferometric reflectometry (GNSS-IR). GPS Solutions 22(3):80. doi:10.1007/s10291-018-0744-8
* Saastamoinen J (1972) Atmospheric Correction for the Troposphere and Stratosphere in Radio Ranging Satellites. In: Henriksen SW, Mancini A, Chovitz BH (eds) The Use of Artificial Satellites for Geodesy, Geophysical Monograph Series 15, 247-251. doi:10.1029/GM015p0247
* Santamaría-Gómez A, Watson C (2017) Remote leveling of tide gauges using GNSS reflectometry: case study at Spring Bay, Australia. GPS Solutions 21(2):451-459. doi:10.1007/s10291-016-0537-x
* Santamaría-Gómez A, Watson C, Gravelle M, King M, Wöppelmann G (2015) Levelling co-located GNSS and tide gauge stations using GNSS reflectometry. Journal of Geodesy 89(3):241-258. doi:10.1007/s00190-014-0784-y. Only the abstract was consulted
* Schaer S, Villiger A, Arnold D, Dach R, Prange L, Jäggi A (2021) The CODE ambiguity-fixed clock and phase bias analysis products: generation, properties, and performance. Journal of Geodesy 95:81. doi:10.1007/s00190-021-01521-9
* Schmid R, Dach R, Collilieux X, Jäggi A, Schmitz M, Dilssner F (2016) Absolute IGS antenna phase center model igs08.atx: status and potential improvements. Journal of Geodesy 90(4):343-364. doi:10.1007/s00190-015-0876-3
* Schön S, Brunner FK (2008) Atmospheric turbulence theory applied to GPS carrier-phase data. Journal of Geodesy 82(1):47-57. doi:10.1007/s00190-007-0156-y
* Sieradzki R, Paziewski J (2025) The low-cost zero-baseline GNSS dataset collected with different antennas. Zenodo. doi:10.5281/zenodo.15789590
* Song M, Wang X, He Z, Jia D, Xiao R, He X (2026) Two decades of Arctic coastal sea ice phenology: a GNSS-IR record from the Beaufort Sea (2003-2023). Zenodo. doi:10.5281/zenodo.18212535
* Soulat F, Caparrini M, Germain O, Lopez-Dekker P, Taani M, Ruffini G (2004) Sea state monitoring using coastal GNSS-R. Geophysical Research Letters 31(21):L21303. doi:10.1029/2004GL020680. <https://arxiv.org/abs/physics/0406029>
* Staudinger M, Stahl K, Seibert J (2014) A drought index accounting for snow. Water Resources Research 50(10):7861-7872. doi:10.1002/2013WR015143. Not consulted itself; the equations are taken from Forthman et al. (2026)
* Takasu T (2013) RTKLIB ver. 2.4.2 Manual, April 29, 2013. <https://github.com/tomojitakasu/RTKLIB/blob/master/doc/manual_2.4.2.pdf>
* Thorsos EI (1988) The validity of the Kirchhoff approximation for rough surface scattering using a Gaussian roughness spectrum. The Journal of the Acoustical Society of America 83(1):78-92. doi:10.1121/1.396188
* Treuhaft RN, Lanyi GE (1986) The Effect of the Dynamic Wet Troposphere on VLBI Measurements. TDA Progress Report 42-84 (October-December 1985), Jet Propulsion Laboratory, 1-17. <https://ipnpr.jpl.nasa.gov/progress_report/42-84/84A.PDF>
* Treuhaft RN, Lanyi GE (1987) The effect of the dynamic wet troposphere on radio interferometric measurements. Radio Science 22(2):251-265. doi:10.1029/RS022i002p00251
* Vallado D, Crawford P, Hujsak R, Kelso TS (2006) Revisiting Spacetrack Report #3. AIAA/AAS Astrodynamics Specialist Conference and Exhibit. doi:10.2514/6.2006-6753
* Van Dierendonck AJ, Fenton P, Ford T (1992) Theory and Performance of Narrow Correlator Spacing in a GPS Receiver. Navigation 39(3):265-283. doi:10.1002/j.2161-4296.1992.tb02276.x
* Verseghy DL (1991) CLASS - a Canadian land surface scheme for GCMs. I. Soil model. International Journal of Climatology 11(2):111-133. Not consulted itself; the equation is taken from Mocko and Sud (2000)
* Walker JG (1984) Satellite constellations. Journal of the British Interplanetary Society 37:559-571. Not consulted itself; standard source of the name and the notation
* Wang T, Yao Z, Lu M (2020) Mesh topology based clock synchronization technique for pseudolite systems. NAVIGATION 67(3):619-632. doi:10.1002/navi.383
* Wanninger L (2012) Carrier-phase inter-frequency biases of GLONASS receivers. Journal of Geodesy 86(2):139-148. doi:10.1007/s00190-011-0502-y
* Wanninger L, Beer S (2015) BeiDou satellite-induced code pseudorange variations: diagnosis and therapy. GPS Solutions 19(4):639-648. doi:10.1007/s10291-014-0423-3
* Wanninger L, Sumaya H, Beer S (2017) Group delay variations of GPS transmitting and receiving antennas. Journal of Geodesy 91(9):1099-1116. doi:10.1007/s00190-017-1012-3
* Westfall BG (1997) Antenna with R-card ground plane. Patent US 5,694,136, Trimble Navigation. Only search results with parts of the text were consulted
* Westfall BG, Stephenson KB (1999) Antenna with ground plane having cutouts. Patent US 5,986,615, Trimble Navigation. Only search results with parts of the text were consulted
* Williams HH, Mueller ME, Deike L (2026) Observations and empirical functions for the ocean surface wave spectrum. <https://arxiv.org/abs/2606.28165>
* Williams SDP (2003) The effect of coloured noise on the uncertainties of rates estimated from geodetic time series. Journal of Geodesy 76(9-10):483-494. doi:10.1007/s00190-002-0283-4
* Wu JT, Wu SC, Hajj GA, Bertiger WI, Lichten SM (1993) Effects of antenna orientation on GPS carrier phase. manuscripta geodaetica 18(2):91-98. doi:10.1007/BF03655303
* Yan P, Jin R, Zhang J, Wang CW, Hsu LT (2026) Jackknife ARAIM: Efficient GNSS Integrity Monitoring for Simultaneous Faults under Non-Gaussian Errors. arXiv:2507.04284v3. <https://arxiv.org/abs/2507.04284>
* Zavorotny VU, Larson KM, Braun JJ, Small EE, Gutmann ED, Bilich AL (2010) A Physical Model for GPS Multipath Caused by Land Reflections: Toward Bare Soil Moisture Retrievals. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing 3(1):100-110. doi:10.1109/JSTARS.2009.2033608
* Zijlstra W, Hof AL (1997) Displacement of the pelvis during human walking: experimental data and model predictions. Gait & Posture 6(3):249-262. doi:10.1016/S0966-6362(97)00021-0
* Zucca C, Tavella P (2005) The clock model and its relationship with the Allan and related variances. IEEE Transactions on Ultrasonics, Ferroelectrics and Frequency Control 52(2):289-296. doi:10.1109/TUFFC.2005.1406554

## Software and data

* pygnsslab: orbits, atmosphere models, file formats and all positioning engines. <https://github.com/PyGnssLab/pygnsslab>
* pyrtcm: decoder of RTCM 3 messages in the tests. <https://github.com/semuconsulting/pyrtcm>
* ERFA (pyerfa): official routines of precession, nutation and Earth rotation. <https://github.com/liberfa/pyerfa>
* brahe: independent propagation of orbits in the tests; source of the table of EGM2008. <https://github.com/duncaneddy/brahe>
* satkit: NRLMSISE-00, with which the density table was computed. <https://github.com/ssmichael1/satkit>
* sgp4: propagation of two-line elements. <https://github.com/brandon-rhodes/python-sgp4>
* cssrlib 1.3.2: decoding of the simulated pages of the Galileo High Accuracy Service. <https://github.com/hirokawa/cssrlib>
* GNSS-SDR 0.0.19: receiver of the simulated samples in the validation; its source has the copy of the primary codes of Galileo E1 that was used. <https://gnss-sdr.org>
* gnssrefl 4.4.0: heights of reflectors in the validation, and the format of the files `snr66`. <https://github.com/kristinemlarson/gnssrefl>
* RTKLIB 2.4.3: independent solutions in the tests. <https://github.com/tomojitakasu/RTKLIB>
* Files in `tests/data`: see the [README there](../tests/data/README.md)
