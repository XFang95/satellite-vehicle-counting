# Public information that substitutes for asking Arman (what we could not get from him directly)

Collected 2026-12-14. Every number below is from a public source (URL given) so the thesis can cite it.

## 1. Emission-factor side

### 1.1 EMEP/EEA guidebook 2023, ch. 1.A.3.b.i-iv (road transport), Tier 1 EFs
Source: https://www.eea.europa.eu/en/analysis/publications/emep-eea-guidebook-2023 (chapter 1.A.3.b.i-iv, Table 3-6)
Tier 1 NOx / PM per kg of fuel (EU-27 2010 fleet average):

| Category | Fuel | NOx g/kg fuel | PM g/kg fuel |
|---|---|---|---|
| PC | Petrol | 3.98 | 0.02 |
| PC | Diesel | 11.77 | 0.78 |
| LCV (<3.5 t) | Diesel | 13.48 | 1.22 |
| HDV (incl. buses) | Diesel | 25.95 | 0.55 |

Multiplying by typical fuel use (PC petrol 7 L/100km, PC diesel 6 L/100km, LCV 9 L/100km,
HDV 30 L/100km; densities 0.74 / 0.83 kg/L) gives the per-km factors used in
`src/emission_weight.py`:

* NOx g/km: PC petrol 0.21, PC diesel 0.59, LCV diesel 1.01, HDV diesel 6.46
  -> HDV/PC-diesel = 11, HDV/PC-petrol = 31 (the r = 10..20 sweep brackets this).
* PM g/km: PC diesel 0.039, LCV 0.091, HDV 0.137 (Tier 1 HDV PM is low because the guidebook's
  HDV PM mean is per kg fuel; PM is much less class-differentiated than NOx in Tier 1).

### 1.2 Emission mass split by vehicle type in TEPs itself (Ganji, EPA 2023 slide 220pm)
The TEPs emission-calculator screenshot prints, for one city/year:
Heavy Commercial Trucks 0.2925, Light Commercial Trucks 0.2223, Commercial Vans & Pick Ups
0.009344, Passenger Car/Truck 0.1264 (tonnes/day; total 0.6505).
-> Shares of emission mass: **HCT 45%, LCT 34%, PC 19%, CV&P 1.4%**; the two truck classes are
**79%** of the inventory. (PDF: epa.gov/system/files/documents/2023-11/220pm_ganji.pdf)

Implication: a type classifier is emission-relevant mainly through its **truck** accuracy;
van vs pickup confusions are worth ~1% of the mass. That reframes the metric we report.

### 1.3 Fleet composition priors (Canada/Ontario)
Statistics Canada, Vehicle registrations 2024 (26.8 M registered in Canada): light-duty
vehicles (cars, MPVs, pickups, vans) = 91.6%, so heavies (trucks/buses) ~8%.
Table 23-10-03-08-01: Ontario 2024 multi-purpose vehicles 4.22 M, pickups 1.27 M.
Sources: statcan.gc.ca/o1/en/app/8601-vehicle-registrations-2024 ;
data.ontario.ca/dataset/vehicle-population-data

## 2. Imagery domain / resolution

* Ganji et al. 2022 (TRC 141:103739) use Google aerial images; Google's aerial layer is
  Maxar/Planet/Airbus imagery, zoom 19 ≈ 0.3 m/px, zoom 20 ≈ 0.15 m/px (varies by city/date).
  A companion McGill/Toronto paper (PMC11480997) states they downloaded Google maps images at
  **zoom levels 18 and 19** via ggmap for road-segment centroids.
* **Liu et al. 2024, IEEE T-ITS 25(10):13323-13338**, "A Deep-Learning Approach to Detect and
  Classify Heavy-Duty Trucks in Satellite Images" (PMC12302943): SkySat imagery at **0.5 m GSD**
  (Planet), CenterNet + Mask R-CNN ensemble, random-orientation HD trucks + shipping containers,
  OSM/GIS post-refinement. Proves HDV detection at 0.5 m is feasible, but only at the
  "truck vs container" granularity — consistent with our GSD ladder showing truck recall
  collapsing between 12.5 and 50 cm.
* **xView** (Lam et al. 2018, 0.3 m WorldView-3, 60 classes): 8 truck child classes
  (pickup truck, utility truck, cargo truck, truck w/ box, truck w/ flatbed, truck w/ liquid,
  truck w/ rear lift, tractor), plus car, van, bus, motorcycle. This is the public stand-in for
  TEPs's 0.3 m Google imagery, and it has the LCT-like classes VEDAI lacks.
* DOTA (Xia et al. 2018): 0.1-0.3 m, only `small-vehicle` / `large-vehicle`.
* COFGA (2021, arXiv 2105.12786): 5-15 cm, 60 fine-grained vehicle categories (sedan/SUV/pickup...)
  -> good upper bound for the GSD curve.
* VEDAI original annotations (Razakarivony & Jurie 2016) carry 4 corners + orientation, which the
  HF VOC conversion dropped -> source for length/width accuracy and OBB labels.

## 3. Recent work using satellite counts for emissions (positioning)

* **Horsler, Baker, Baiz 2023** (arXiv 2312.10551): satellite image of a motorway -> 15-min
  counts -> local-authority AADT -> GHG emissions per vehicle type (UK); AADT R2 0.92, emissions
  R2 0.78 (motorway). Reinforces: type-resolved counts enter the emission model multiplied by
  type-specific factors.
* **Ghosal et al. 2024** (arXiv 2410.19773): YOLO (v8-v10) + T-Rex detection -> gridded vehicular
  emission inventory (netCDF) for WRF-Chem, India; F1 0.72 @ conf 0.414; counts only, no vehicle
  types. Shows the downstream consumer (gridded inventory) accepts simple vehicle counts — a
  type-resolved inventory is the open improvement.
* **Dense-TNT** (Luo et al., Sensors 2024, 24(23):7662; the proposal's [3]): DensNet+TNT,
  sedan vs pickup accuracy 0.73-0.81.
* **Ghosal/Liu** both use **YOLO-family** detectors; our YOLO11s (512 px) + crop-classifier
  two-stage is directly comparable.

## 4. Consequence for our numbers (computed, not literature)

With the TEPs emission-mass shares (LDV 0.19, LCV 0.014, HGV 0.79) and the VEDAI-derived
confusion at 12.5 cm (HGV = truck only, NOx r = 10-15), naively feeding predicted type counts
into the TEPs calculator gives **NOx total bias ≈ -30%** (capture of emission mass ≈ 0.63);
at 100 cm it is ≈ -40%. That is the single most important number to report, and it is fixable
either by (a) confusion-matrix reweighting, (b) more truck training data, or (c) higher GSD.
