# Forecasting evaluation

_Generated 2026-12-02T10:52:31+00:00 by `python -m backend.forecasting.evaluation`. Measured with rolling-origin backtests; nothing is estimated._

## real · 30 most requested skills · weekly shares · horizon 4

Each model is fitted only on data before each origin. Relative MAE = model MAE / naive MAE, so below 1 means it beats carrying the last value forward.

| Model | Best on (skills) | Median relative MAE | Beats naive on |
|---|---|---|---|
| ses | 7 | 0.879 | 90% |
| holt_damped | 1 | 0.899 | 80% |
| prophet | 11 | 0.902 | 63% |
| arima | 3 | 0.961 | 60% |
| naive | 2 | 1.000 | 0% |
| drift | 0 | 1.033 | 0% |
| mean | 6 | 1.094 | 43% |

<details><summary>Per skill (MAE in percentage points)</summary>

| Skill | Points | Best | arima | drift | holt_damped | mean | naive | prophet | ses |
|---|---|---|---|---|---|---|---|---|---|
| SQL | 52 | arima | 0.674 | 0.712 | 0.688 | 1.586 | 0.697 | 0.722 | 0.677 |
| Python | 52 | ses | 0.907 | 0.853 | 0.821 | 1.062 | 0.832 | 0.932 | 0.806 |
| AWS | 52 | ses | 0.581 | 0.570 | 0.515 | 0.513 | 0.546 | 0.493 | 0.453 |
| Azure | 52 | mean | 0.514 | 0.673 | 0.532 | 0.493 | 0.646 | 0.570 | 0.520 |
| R | 52 | ses | 0.908 | 0.922 | 0.941 | 1.557 | 0.901 | 0.921 | 0.879 |
| Excel | 52 | prophet | 0.732 | 0.818 | 0.689 | 0.696 | 0.790 | 0.680 | 0.696 |
| Tableau | 52 | ses | 0.560 | 0.506 | 0.550 | 1.067 | 0.496 | 0.589 | 0.487 |
| Apache Spark | 52 | naive | 0.719 | 0.526 | 0.542 | 1.314 | 0.518 | 0.679 | 0.533 |
| Power BI | 52 | ses | 0.499 | 0.619 | 0.523 | 0.501 | 0.572 | 0.516 | 0.496 |
| Java | 52 | prophet | 0.502 | 0.553 | 0.466 | 0.897 | 0.543 | 0.445 | 0.477 |
| Hadoop | 52 | prophet | 0.438 | 0.502 | 0.443 | 1.016 | 0.486 | 0.433 | 0.462 |
| Scala | 52 | naive | 0.370 | 0.335 | 0.358 | 0.761 | 0.323 | 0.348 | 0.351 |
| Snowflake | 52 | mean | 0.277 | 0.317 | 0.266 | 0.219 | 0.308 | 0.343 | 0.275 |
| Databricks | 52 | mean | 0.465 | 0.550 | 0.438 | 0.402 | 0.519 | 0.515 | 0.436 |
| Google Cloud | 52 | mean | 0.260 | 0.357 | 0.297 | 0.255 | 0.342 | 0.294 | 0.257 |
| Git | 52 | prophet | 0.337 | 0.352 | 0.247 | 0.363 | 0.343 | 0.244 | 0.283 |
| Apache Kafka | 52 | prophet | 0.396 | 0.385 | 0.368 | 0.812 | 0.376 | 0.358 | 0.400 |
| NoSQL | 52 | holt_damped | 0.474 | 0.349 | 0.316 | 0.612 | 0.338 | 0.457 | 0.316 |
| Apache Airflow | 52 | ses | 0.355 | 0.352 | 0.346 | 0.348 | 0.340 | 0.491 | 0.311 |
| Oracle Database | 52 | prophet | 0.286 | 0.309 | 0.235 | 0.296 | 0.298 | 0.234 | 0.244 |
| Go | 52 | prophet | 0.356 | 0.349 | 0.294 | 0.422 | 0.338 | 0.256 | 0.297 |
| Docker | 52 | prophet | 0.271 | 0.317 | 0.264 | 0.379 | 0.307 | 0.258 | 0.275 |
| SAS | 52 | prophet | 0.404 | 0.430 | 0.376 | 0.748 | 0.418 | 0.339 | 0.372 |
| SQL Server | 52 | prophet | 0.357 | 0.420 | 0.336 | 0.357 | 0.407 | 0.333 | 0.348 |
| Kubernetes | 52 | prophet | 0.308 | 0.311 | 0.260 | 0.370 | 0.297 | 0.243 | 0.258 |
| Amazon Redshift | 52 | ses | 0.331 | 0.323 | 0.329 | 0.352 | 0.312 | 0.362 | 0.304 |
| TensorFlow | 52 | mean | 0.347 | 0.376 | 0.327 | 0.309 | 0.363 | 0.311 | 0.312 |
| PySpark | 52 | arima | 0.265 | 0.346 | 0.308 | 0.274 | 0.332 | 0.300 | 0.282 |
| Pandas | 52 | mean | 0.224 | 0.269 | 0.228 | 0.196 | 0.260 | 0.287 | 0.213 |
| Linux | 52 | arima | 0.239 | 0.287 | 0.242 | 0.271 | 0.281 | 0.250 | 0.245 |

</details>

## original_synthetic · 30 most requested skills · monthly shares · horizon 4

Each model is fitted only on data before each origin. Relative MAE = model MAE / naive MAE, so below 1 means it beats carrying the last value forward.

| Model | Best on (skills) | Median relative MAE | Beats naive on |
|---|---|---|---|
| mean | 14 | 0.745 | 100% |
| ses | 4 | 0.746 | 100% |
| arima | 7 | 0.794 | 90% |
| holt_damped | 4 | 0.827 | 80% |
| prophet | 1 | 0.845 | 70% |
| naive | 0 | 1.000 | 0% |
| drift | 0 | 1.117 | 0% |

<details><summary>Per skill (MAE in percentage points)</summary>

| Skill | Points | Best | arima | drift | holt_damped | mean | naive | prophet | ses |
|---|---|---|---|---|---|---|---|---|---|
| Troubleshooting | 25 | mean | 0.319 | 0.444 | 0.333 | 0.288 | 0.373 | 0.315 | 0.288 |
| UI Design | 25 | ses | 0.143 | 0.202 | 0.192 | 0.143 | 0.164 | 0.253 | 0.143 |
| UX Design | 25 | arima | 0.199 | 0.334 | 0.240 | 0.199 | 0.302 | 0.265 | 0.213 |
| Responsive Design | 25 | mean | 0.276 | 0.338 | 0.272 | 0.200 | 0.256 | 0.355 | 0.235 |
| Python | 25 | holt_damped | 0.290 | 0.364 | 0.287 | 0.290 | 0.333 | 0.291 | 0.311 |
| Wireframing and Prototyping | 25 | ses | 0.228 | 0.373 | 0.237 | 0.228 | 0.340 | 0.238 | 0.228 |
| Usability Testing | 25 | mean | 0.233 | 0.327 | 0.238 | 0.233 | 0.293 | 0.235 | 0.233 |
| Java | 25 | ses | 0.224 | 0.320 | 0.229 | 0.220 | 0.293 | 0.265 | 0.220 |
| Data Analysis | 25 | mean | 0.195 | 0.278 | 0.205 | 0.193 | 0.249 | 0.209 | 0.193 |
| SQL | 25 | arima | 0.169 | 0.303 | 0.198 | 0.169 | 0.277 | 0.218 | 0.175 |
| Network Monitoring | 25 | arima | 0.208 | 0.324 | 0.221 | 0.214 | 0.302 | 0.223 | 0.214 |
| Database Management | 25 | holt_damped | 0.192 | 0.318 | 0.180 | 0.182 | 0.271 | 0.218 | 0.182 |
| Network Administration | 25 | mean | 0.191 | 0.233 | 0.173 | 0.158 | 0.207 | 0.173 | 0.158 |
| Front-End Development | 25 | mean | 0.165 | 0.248 | 0.167 | 0.132 | 0.180 | 0.261 | 0.133 |
| CSS | 25 | mean | 0.175 | 0.238 | 0.206 | 0.134 | 0.172 | 0.260 | 0.134 |
| HTML | 25 | mean | 0.175 | 0.238 | 0.206 | 0.134 | 0.172 | 0.260 | 0.134 |
| Data Security | 25 | holt_damped | 0.218 | 0.331 | 0.201 | 0.216 | 0.299 | 0.206 | 0.216 |
| JavaScript | 25 | mean | 0.138 | 0.237 | 0.173 | 0.113 | 0.162 | 0.271 | 0.116 |
| API Development | 25 | mean | 0.172 | 0.245 | 0.183 | 0.162 | 0.219 | 0.193 | 0.162 |
| Backup and Recovery | 25 | arima | 0.120 | 0.228 | 0.132 | 0.130 | 0.212 | 0.132 | 0.130 |
| Scalability | 25 | mean | 0.169 | 0.205 | 0.146 | 0.139 | 0.192 | 0.147 | 0.139 |
| System Administration | 25 | holt_damped | 0.171 | 0.233 | 0.166 | 0.172 | 0.219 | 0.176 | 0.177 |
| Network Security | 25 | mean | 0.176 | 0.189 | 0.158 | 0.147 | 0.184 | 0.154 | 0.147 |
| Cloud Computing | 25 | arima | 0.129 | 0.231 | 0.162 | 0.141 | 0.196 | 0.166 | 0.141 |
| Cross-Browser Compatibility | 25 | arima | 0.121 | 0.219 | 0.135 | 0.121 | 0.140 | 0.248 | 0.131 |
| Cybersecurity | 25 | mean | 0.124 | 0.166 | 0.108 | 0.105 | 0.152 | 0.112 | 0.105 |
| Test Planning | 25 | arima | 0.145 | 0.212 | 0.210 | 0.148 | 0.183 | 0.249 | 0.177 |
| Quality Assurance | 25 | mean | 0.125 | 0.222 | 0.176 | 0.119 | 0.198 | 0.224 | 0.134 |
| IT Infrastructure | 25 | prophet | 0.136 | 0.178 | 0.116 | 0.134 | 0.167 | 0.112 | 0.134 |
| User Research | 25 | ses | 0.191 | 0.307 | 0.171 | 0.171 | 0.280 | 0.175 | 0.171 |

</details>
