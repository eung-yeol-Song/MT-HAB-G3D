# Data

`daily_station_day.csv` is the input of every experiment in this repository: one row per
station and day for the 17 coastal stations of the Marine Water Quality Automatic Monitoring
Network (32,181 rows, 2014-10-01 to 2020-12-31; the experiments use 2015–2020).

Direct download:
<https://github.com/eung-yeol-Song/MT-HAB-G3D/raw/main/data/daily_station_day.csv> (6.3 MB)

To run the pipeline, copy the file to `outputs/`:

```bash
mkdir -p outputs && cp data/daily_station_day.csv outputs/
```

## Columns

| Column | Content |
|---|---|
| `station` | station name (Korean; English names below) |
| `date`, `year`, `doy` | calendar day, year, day of year |
| `ec`, `temp`, `ph`, `do`, `salinity`, `chl`, `cod` | daily mean of electrical conductivity, water temperature, pH, dissolved oxygen, salinity, chlorophyll-a and chemical oxygen demand |
| `turbidity` | daily median of turbidity |
| `cov_<variable>` | share of the expected records of that day that were valid |
| `redtide_10km`, `redtide_30km` | 1 if a red tide was reported within 10 km / 30 km of the station on that day, else 0 |

An empty cell is a day without a valid daily value.

## Sources

The water-quality records are measured by the Korea Marine Environment Management Corporation
(KOEM) and published through the Marine Environment Information System (MEIS,
<https://meis.go.kr>) and the Public Data Portal (<https://www.data.go.kr>, one dataset per
station, listed below; free of charge, no restriction on the scope of use). The red-tide
reports come from the Red Tide Information System of the National Institute of Fisheries
Science (NIFS, <https://www.nifs.go.kr/portal/pcon0000040/systA/actionConts.do>).

| Station (file) | Station (manuscript) | Public Data Portal dataset |
|---|---|---|
| 인천송도 | Incheon-Songdo | <https://www.data.go.kr/data/15068986/fileData.do> |
| 시화조력 | Sihwa-tidal | <https://www.data.go.kr/data/15044187/fileData.do> |
| 시화반월 | Sihwa-Banwol | <https://www.data.go.kr/data/15044188/fileData.do> |
| 금강하구 | Geum estuary | <https://www.data.go.kr/data/15044195/fileData.do> |
| 새만금 | Saemangeum | <https://www.data.go.kr/data/15068988/fileData.do> |
| 영산영암 | Yeongsan-Yeongam | <https://www.data.go.kr/data/15044185/fileData.do> |
| 영산목포 | Yeongsan-Mokpo | <https://www.data.go.kr/data/15044186/fileData.do> |
| 광양망덕 | Gwangyang-Mangdeok | <https://www.data.go.kr/data/15044197/fileData.do> |
| 광양초남 | Gwangyang-Chonam | <https://www.data.go.kr/data/15044196/fileData.do> |
| 광양적량 | Gwangyang-Jeokryang | <https://www.data.go.kr/data/15068989/fileData.do> |
| 마산양덕 | Masan-Yangdeok | <https://www.data.go.kr/data/15044190/fileData.do> |
| 마산봉암 | Masan-Bongam | <https://www.data.go.kr/data/15044192/fileData.do> |
| 마산삼귀 | Masan-Samgwi | <https://www.data.go.kr/data/15044191/fileData.do> |
| 울산온산 | Ulsan-Onsan | <https://www.data.go.kr/data/15068985/fileData.do> |
| 부산수영 | Busan-Suyeong | <https://www.data.go.kr/data/15044189/fileData.do> |
| 낙동을숙 | Nakdong-Eulsuk | <https://www.data.go.kr/data/15044193/fileData.do> |
| 낙동명지 | Nakdong-Myeongji | <https://www.data.go.kr/data/15044194/fileData.do> |

The monitoring data and the red-tide reports remain subject to the terms of KOEM and NIFS and
are not covered by the MIT license of the code.
