# Data inspection report

File: `raw/UNSW-NB15_1.csv` (raw, nothing modified)

Required columns present: `srcip`, `dstip`, `Stime`, `Label`, `attack_cat`

## Shape

700001 rows x 49 columns

## Column types

| Column | dtype |
|---|---|
| `srcip` | str |
| `sport` | str |
| `dstip` | str |
| `dsport` | str |
| `proto` | str |
| `state` | str |
| `dur` | float64 |
| `sbytes` | int64 |
| `dbytes` | int64 |
| `sttl` | int64 |
| `dttl` | int64 |
| `sloss` | int64 |
| `dloss` | int64 |
| `service` | str |
| `Sload` | float64 |
| `Dload` | float64 |
| `Spkts` | int64 |
| `Dpkts` | int64 |
| `swin` | int64 |
| `dwin` | int64 |
| `stcpb` | int64 |
| `dtcpb` | int64 |
| `smeansz` | int64 |
| `dmeansz` | int64 |
| `trans_depth` | int64 |
| `res_bdy_len` | int64 |
| `Sjit` | float64 |
| `Djit` | float64 |
| `Stime` | int64 |
| `Ltime` | int64 |
| `Sintpkt` | float64 |
| `Dintpkt` | float64 |
| `tcprtt` | float64 |
| `synack` | float64 |
| `ackdat` | float64 |
| `is_sm_ips_ports` | int64 |
| `ct_state_ttl` | int64 |
| `ct_flw_http_mthd` | int64 |
| `is_ftp_login` | int64 |
| `ct_ftp_cmd` | int64 |
| `ct_srv_src` | int64 |
| `ct_srv_dst` | int64 |
| `ct_dst_ltm` | int64 |
| `ct_src_ltm` | int64 |
| `ct_src_dport_ltm` | int64 |
| `ct_dst_sport_ltm` | int64 |
| `ct_dst_src_ltm` | int64 |
| `attack_cat` | str |
| `Label` | int64 |

## Missing values (columns with at least one)

| Column | Missing |
|---|---|
| `'attack_cat'` | 677786 |

## Label

| Label | Rows |
|---|---|
| `0` | 677786 |
| `1` | 22215 |

Attack share: 3.17%

## attack_cat (exact values, after reading, before any cleaning)

| attack_cat | Rows |
|---|---|
| `nan` | 677786 |
| `'Generic'` | 7522 |
| `'Exploits'` | 5409 |
| `' Fuzzers'` | 5051 |
| `'Reconnaissance'` | 1759 |
| `'DoS'` | 1167 |
| `'Backdoors'` | 534 |
| `'Analysis'` | 526 |
| `'Shellcode'` | 223 |
| `'Worms'` | 24 |

Values shown with `repr` so leading or trailing spaces are visible.

## Port columns

Non-numeric values (not counting blanks): sport=8, dsport=63

## Source addresses and windows

- Unique `srcip`: 40
- Flows per `srcip`: min=1, median=562, max=67209
- `srcip` with at least 10 flows: 32
- Windows of 10 flows (no overlap): 69983
- Flows kept in windows: 699830 of 700001 (100.0%)

## Stime range

2015-01-22 11:49:37 to 2015-01-22 19:44:02 (UTC)
