# Enterprise AIOps dataset — data dictionary

Synthetic training data, generated with seed 42. Not real production telemetry. 200,000 rows, 50 columns, 100 simulated servers, sampled every 5 minutes in UTC from 2026-09-01 through 2026-09-07 20:55 UTC. There are 198,000 original observations and 2,000 exact duplicate rows, shuffled. Incidents occur in multi-sample episodes; metrics have shared load patterns, random noise, and weak simulated pre-incident signals. The simplified generator is not validated against actual enterprise systems.

## Columns

| Column | Meaning | Expected type / unit |
|---|---|---|
| timestamp | Time of measurement | UTC datetime |
| record_id | Unique observation identifier before duplicates | string |
| server_id | Simulated server identifier | string |
| region | Cloud region | category |
| environment | Production, staging or development | category |
| os | Operating system | category |
| service | Application service | category |
| instance_type | Nominal RAM capacity | GB category |
| cpu_usage_pct | CPU utilization | percent |
| cpu_load_1m | One-minute average CPU load | numeric load |
| cpu_temp_c | CPU temperature | Celsius |
| cpu_iowait_pct | CPU time waiting for I/O | percent |
| memory_usage_pct | RAM utilization | percent |
| memory_available_mb | Available RAM | MB |
| swap_usage_pct | Swap utilization | percent |
| disk_usage_pct | Disk capacity used | percent |
| disk_read_mb_s | Disk read throughput | MB/s |
| disk_write_mb_s | Disk write throughput | MB/s |
| disk_iops | Disk operations per second | count/s |
| disk_latency_ms | Disk I/O latency | ms |
| network_in_mbps | Incoming network throughput | Mbps |
| network_out_mbps | Outgoing network throughput | Mbps |
| network_latency_ms | Network round-trip latency | ms |
| packet_loss_pct | Network packet loss | percent |
| tcp_connections | Active TCP connections | count |
| request_rate_rps | Application requests per second | requests/s |
| response_time_ms | Average API response time | ms |
| p95_response_time_ms | 95th percentile API response time | ms |
| error_rate_pct | Application error rate | percent |
| http_5xx_count | Server errors over the 5-minute interval | count |
| http_4xx_count | Client errors over the 5-minute interval | count |
| db_connections | Active database connections | count |
| db_query_latency_ms | Database query latency | ms |
| db_lock_wait_ms | Database lock wait | ms |
| cache_hit_pct | Cache hit ratio | percent |
| queue_depth | Outstanding jobs | count |
| active_pods | Active Kubernetes pods | count |
| pod_restarts | Pod restarts in the interval | count |
| container_cpu_throttling_pct | Container CPU throttling | percent |
| log_level | Observable application log level | INFO/WARN/ERROR |
| log_message | Generic operational log message | text |
| http_status_code | Representative HTTP status observed | category |
| uptime_hours | Approximate uptime proxy (simplified) | hours |
| deployment_recent | Recent deployment indicator | 0/1 |
| thread_count | Active application threads | count |
| gc_pause_ms | Garbage collection pause | ms |
| incident_type | Simulated current incident category, or normal | target, category |
| is_anomaly | Current incident present | target, 0/1 |
| incident_severity | Current simulated severity: none/medium/high/critical | target, category |
| incident_next_30m | Any incident in the next six 5-minute samples on the same server (excluding current sample) | target, 0/1 or missing |

## Cleaning exercises

- Remove exact duplicates and verify record IDs.
- Parse timestamp using `pd.to_datetime(..., errors='coerce', utc=True)`. Drop rows with invalid timestamps for chronological analysis.
- Convert mixed numeric strings using `pd.to_numeric(..., errors='coerce')`.
- Normalize text categories using nullable string dtype, `.str.strip().str.lower()`. Treat literal `nan`, `unknown`, `not_recorded`, `--` as missing when appropriate.
- Validate percentages in [0,100], nonnegative counts/latencies, and temperature plausibility. Obvious injected invalid values include negative percentages, percentages above 100, negative latencies, and extreme latency spikes. Very large positive values should be flagged rather than automatically erased in real AIOps, since genuine anomalies are the signal. In this synthetic dataset, network latency above 800 ms and response time above 2500 ms are outside the generator's clean range.
- Fit imputers, categorical encoders, scalers and any learned outlier thresholds on training data only. Missing future target values must NOT be imputed; they represent incomplete forecast horizons at the end of the observation period.
- Keep labels separate from features. Do not use identifiers as model features by default. For chronological modeling, sort by timestamp, split by time (not randomly) and for future predictions leave at least a 30-minute gap at split boundaries. For rolling features, group by server and use only present/past observations; account for missing intervals.

## Model exercises

| Goal | Target | Starting model |
|---|---|---|
| Detect current anomalies | is_anomaly | Logistic Regression / Isolation Forest (unsupervised, labels for evaluation only) |
| Classify current incident type | incident_type | Random Forest |
| Classify current incident severity | incident_severity | Random Forest |
| Predict upcoming incident | incident_next_30m | Gradient boosting / Logistic Regression |
| Forecast resource utilization | Future shifted cpu_usage_pct or memory_usage_pct, per server | Time series model |

For any of the first four tasks, exclude all four label columns from X, including the chosen label. Use current telemetry only. For early warning of new incidents, restrict the forecasting task to currently normal rows (using is_anomaly to filter, never as a feature); otherwise the future label includes ongoing incident persistence. A model trained on this synthetic data is a learning demonstration, not a production-ready incident detector or proof of causal root cause. Report macro F1, per-class precision/recall, and a confusion matrix; compare against a majority-class baseline. For forecast evaluation, report precision-recall AUC and compare against an appropriate baseline.

## Raw class counts (including duplicates)

| Class | Rows |
|---|---:|
| normal | 172833 |
| high_cpu | 4895 |
| memory_leak | 4222 |
| database_bottleneck | 3513 |
| disk_overload | 3494 |
| network_congestion | 3394 |
| traffic_overload | 3177 |
| kubernetes_pod_failure | 2471 |
| application_crash | 2001 |

There are 49,969 actual null cells as represented before CSV export, including 605 null future labels (including duplicates). Additional invalid placeholders may be interpreted as missing on import. Data defects are intentional; no model has been trained as part of this dataset delivery.
