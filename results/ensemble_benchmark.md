# Ensemble Diff Comparative Benchmark

Repeated runs per engine: **3**. Runtime is the median total engine-call time across dataset pairs; Git process and temporary-file overhead are included.

Partial correspondence scoring excludes ground-truth rows containing `-1` from the accuracy/coverage denominator. Unmatched old lines are unresolved, not confirmed deletions.

| Engine | GT rows | Correct | Incorrect | Missing | Accuracy | Precision | Coverage | Median ms | Accepted | Unresolved old |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python difflib baseline | 77 | 43 | 6 | 29 | 59.72% | 87.76% | 59.72% | 0.332 | 49 | 28 |
| Myers-Line | 77 | 57 | 4 | 15 | 79.17% | 93.44% | 79.17% | 111.414 | 61 | 16 |
| Minimal-Line | 77 | 57 | 4 | 15 | 79.17% | 93.44% | 79.17% | 78.723 | 61 | 16 |
| Patience-Line | 77 | 55 | 3 | 17 | 76.39% | 94.83% | 76.39% | 64.105 | 58 | 19 |
| Histogram-Line | 77 | 55 | 3 | 17 | 76.39% | 94.83% | 76.39% | 66.160 | 58 | 19 |
| Myers-Token | 77 | 47 | 22 | 25 | 65.28% | 68.12% | 65.28% | 55.039 | 69 | 8 |
| Minimal-Token | 77 | 47 | 22 | 25 | 65.28% | 68.12% | 65.28% | 56.029 | 69 | 8 |
| Patience-Token | 77 | 56 | 7 | 16 | 77.78% | 88.89% | 77.78% | 55.398 | 63 | 14 |
| Histogram-Token | 77 | 56 | 7 | 16 | 77.78% | 88.89% | 77.78% | 45.859 | 63 | 14 |
| Four-judge line ensemble | 77 | 54 | 2 | 18 | 75.00% | 96.43% | 75.00% | 179.775 | 56 | 21 |
| Four-judge token ensemble | 77 | 47 | 7 | 25 | 65.28% | 87.04% | 65.28% | 345.010 | 54 | 23 |
| Full eight-judge ensemble | 77 | 51 | 3 | 21 | 70.83% | 94.44% | 70.83% | 361.614 | 54 | 23 |
| Full ensemble + movement | 77 | 60 | 3 | 12 | 83.33% | 95.24% | 83.33% | 360.682 | 63 | 14 |

## Incorrect mapping details

### Python difflib baseline

- calculator: old line 10 `    }`; expected new line 4 `    }`; predicted new line 13 `    }`.
- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- counter: old line 8 `    }`; expected new line 12 `    }`; predicted new line 6 `    }`.
- counter: old line 12 `}`; expected new line 13 `}`; predicted new line 12 `    }`.
- mincostclimbingstairs: old line 11 `            else{`; expected new line -1 ``; predicted new line 14 `        else{`.
- mincostclimbingstairs: old line 10 `            }`; expected new line -1 ``; predicted new line 13 `        }`.

### Myers-Line

- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- mincostclimbingstairs: old line 16 `            return dp[dp.size()-1];`; expected new line 15 `            return dp[dp.size()-1];`; predicted new line 12 `            return dp[dp.size()-2];`.
- mincostclimbingstairs: old line 19 `            return dp[dp.size()-2];`; expected new line 12 `            return dp[dp.size()-2];`; predicted new line 15 `            return dp[dp.size()-1];`.
- mincostclimbingstairs: old line 10 `            }`; expected new line -1 ``; predicted new line 9 `        }`.

### Minimal-Line

- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- mincostclimbingstairs: old line 16 `            return dp[dp.size()-1];`; expected new line 15 `            return dp[dp.size()-1];`; predicted new line 12 `            return dp[dp.size()-2];`.
- mincostclimbingstairs: old line 19 `            return dp[dp.size()-2];`; expected new line 12 `            return dp[dp.size()-2];`; predicted new line 15 `            return dp[dp.size()-1];`.
- mincostclimbingstairs: old line 10 `            }`; expected new line -1 ``; predicted new line 9 `        }`.

### Patience-Line

- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- mincostclimbingstairs: old line 20 `        }   `; expected new line 16 `        }   `; predicted new line 13 `        }`.
- mincostclimbingstairs: old line 10 `            }`; expected new line -1 ``; predicted new line 9 `        }`.

### Histogram-Line

- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- mincostclimbingstairs: old line 20 `        }   `; expected new line 16 `        }   `; predicted new line 13 `        }`.
- mincostclimbingstairs: old line 10 `            }`; expected new line -1 ``; predicted new line 9 `        }`.

### Myers-Token

- calculator: old line 2 `    public int add(int a, int b) {`; expected new line 5 `    public int add(int a, int b) {`; predicted new line 2 `    public int multiply(int a, int b) {`.
- calculator: old line 3 `        return a + b;`; expected new line 6 `        return a + b;`; predicted new line 3 `        return a * b;`.
- calculator: old line 4 `    }`; expected new line 7 `    }`; predicted new line 4 `    }`.
- calculator: old line 5 `    public int subtract(int a, int b) {`; expected new line 8 `    public int subtract(int a, int b) {`; predicted new line 5 `    public int add(int a, int b) {`.
- calculator: old line 6 `        return a - b;`; expected new line 9 `        return a - b;`; predicted new line 6 `        return a + b;`.
- calculator: old line 7 `    }`; expected new line 10 `    }`; predicted new line 7 `    }`.
- calculator: old line 8 `    public int multiply(int a, int b) {`; expected new line 2 `    public int multiply(int a, int b) {`; predicted new line 8 `    public int subtract(int a, int b) {`.
- calculator: old line 9 `        return a * b;`; expected new line 3 `        return a * b;`; predicted new line 9 `        return a - b;`.
- calculator: old line 10 `    }`; expected new line 4 `    }`; predicted new line 10 `    }`.
- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- counter: old line 6 `    public void increment() {`; expected new line 10 `    public void increment() {`; predicted new line 7 `    public int getCount() {`.
- counter: old line 7 `        count++;`; expected new line 11 `        count += 1;`; predicted new line 8 `        return count;`.
- counter: old line 8 `    }`; expected new line 12 `    }`; predicted new line 9 `    }`.
- counter: old line 9 `    public int getCount() {`; expected new line 7 `    public int getCount() {`; predicted new line 10 `    public void increment() {`.
- counter: old line 10 `        return count;`; expected new line 8 `        return count;`; predicted new line 11 `        count += 1;`.
- counter: old line 11 `    }`; expected new line 9 `    }`; predicted new line 12 `    }`.
- mincostclimbingstairs: old line 16 `            return dp[dp.size()-1];`; expected new line 15 `            return dp[dp.size()-1];`; predicted new line 12 `            return dp[dp.size()-2];`.
- mincostclimbingstairs: old line 19 `            return dp[dp.size()-2];`; expected new line 12 `            return dp[dp.size()-2];`; predicted new line 15 `            return dp[dp.size()-1];`.
- mincostclimbingstairs: old line 13 `            }`; expected new line -1 ``; predicted new line 9 `        }`.
- mincostclimbingstairs: old line 12 `                dp.push_back(dp[i-1] + cost[i]);`; expected new line -1 ``; predicted new line 8 `            dp.push_back(min(dp[i - 1], dp[i - 2]) + cost[i]);`.
- perfectsquares: old line 11 `                    m = min(c,m);`; expected new line 12 `                    m = c;`; predicted new line 11 `                    if(c < m){`.
- perfectsquares: old line 12 `                }`; expected new line 14 `                }`; predicted new line 13 `                    }`.

### Minimal-Token

- calculator: old line 2 `    public int add(int a, int b) {`; expected new line 5 `    public int add(int a, int b) {`; predicted new line 2 `    public int multiply(int a, int b) {`.
- calculator: old line 3 `        return a + b;`; expected new line 6 `        return a + b;`; predicted new line 3 `        return a * b;`.
- calculator: old line 4 `    }`; expected new line 7 `    }`; predicted new line 4 `    }`.
- calculator: old line 5 `    public int subtract(int a, int b) {`; expected new line 8 `    public int subtract(int a, int b) {`; predicted new line 5 `    public int add(int a, int b) {`.
- calculator: old line 6 `        return a - b;`; expected new line 9 `        return a - b;`; predicted new line 6 `        return a + b;`.
- calculator: old line 7 `    }`; expected new line 10 `    }`; predicted new line 7 `    }`.
- calculator: old line 8 `    public int multiply(int a, int b) {`; expected new line 2 `    public int multiply(int a, int b) {`; predicted new line 8 `    public int subtract(int a, int b) {`.
- calculator: old line 9 `        return a * b;`; expected new line 3 `        return a * b;`; predicted new line 9 `        return a - b;`.
- calculator: old line 10 `    }`; expected new line 4 `    }`; predicted new line 10 `    }`.
- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- counter: old line 6 `    public void increment() {`; expected new line 10 `    public void increment() {`; predicted new line 7 `    public int getCount() {`.
- counter: old line 7 `        count++;`; expected new line 11 `        count += 1;`; predicted new line 8 `        return count;`.
- counter: old line 8 `    }`; expected new line 12 `    }`; predicted new line 9 `    }`.
- counter: old line 9 `    public int getCount() {`; expected new line 7 `    public int getCount() {`; predicted new line 10 `    public void increment() {`.
- counter: old line 10 `        return count;`; expected new line 8 `        return count;`; predicted new line 11 `        count += 1;`.
- counter: old line 11 `    }`; expected new line 9 `    }`; predicted new line 12 `    }`.
- mincostclimbingstairs: old line 16 `            return dp[dp.size()-1];`; expected new line 15 `            return dp[dp.size()-1];`; predicted new line 12 `            return dp[dp.size()-2];`.
- mincostclimbingstairs: old line 19 `            return dp[dp.size()-2];`; expected new line 12 `            return dp[dp.size()-2];`; predicted new line 15 `            return dp[dp.size()-1];`.
- mincostclimbingstairs: old line 13 `            }`; expected new line -1 ``; predicted new line 9 `        }`.
- mincostclimbingstairs: old line 12 `                dp.push_back(dp[i-1] + cost[i]);`; expected new line -1 ``; predicted new line 8 `            dp.push_back(min(dp[i - 1], dp[i - 2]) + cost[i]);`.
- perfectsquares: old line 11 `                    m = min(c,m);`; expected new line 12 `                    m = c;`; predicted new line 11 `                    if(c < m){`.
- perfectsquares: old line 12 `                }`; expected new line 14 `                }`; predicted new line 13 `                    }`.

### Patience-Token

- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- mincostclimbingstairs: old line 16 `            return dp[dp.size()-1];`; expected new line 15 `            return dp[dp.size()-1];`; predicted new line 12 `            return dp[dp.size()-2];`.
- mincostclimbingstairs: old line 19 `            return dp[dp.size()-2];`; expected new line 12 `            return dp[dp.size()-2];`; predicted new line 15 `            return dp[dp.size()-1];`.
- mincostclimbingstairs: old line 13 `            }`; expected new line -1 ``; predicted new line 9 `        }`.
- mincostclimbingstairs: old line 12 `                dp.push_back(dp[i-1] + cost[i]);`; expected new line -1 ``; predicted new line 8 `            dp.push_back(min(dp[i - 1], dp[i - 2]) + cost[i]);`.
- perfectsquares: old line 11 `                    m = min(c,m);`; expected new line 12 `                    m = c;`; predicted new line 11 `                    if(c < m){`.
- perfectsquares: old line 12 `                }`; expected new line 14 `                }`; predicted new line 13 `                    }`.

### Histogram-Token

- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- mincostclimbingstairs: old line 16 `            return dp[dp.size()-1];`; expected new line 15 `            return dp[dp.size()-1];`; predicted new line 12 `            return dp[dp.size()-2];`.
- mincostclimbingstairs: old line 19 `            return dp[dp.size()-2];`; expected new line 12 `            return dp[dp.size()-2];`; predicted new line 15 `            return dp[dp.size()-1];`.
- mincostclimbingstairs: old line 13 `            }`; expected new line -1 ``; predicted new line 9 `        }`.
- mincostclimbingstairs: old line 12 `                dp.push_back(dp[i-1] + cost[i]);`; expected new line -1 ``; predicted new line 8 `            dp.push_back(min(dp[i - 1], dp[i - 2]) + cost[i]);`.
- perfectsquares: old line 11 `                    m = min(c,m);`; expected new line 12 `                    m = c;`; predicted new line 11 `                    if(c < m){`.
- perfectsquares: old line 12 `                }`; expected new line 14 `                }`; predicted new line 13 `                    }`.

### Four-judge line ensemble

- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- mincostclimbingstairs: old line 10 `            }`; expected new line -1 ``; predicted new line 9 `        }`.

### Four-judge token ensemble

- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- mincostclimbingstairs: old line 16 `            return dp[dp.size()-1];`; expected new line 15 `            return dp[dp.size()-1];`; predicted new line 12 `            return dp[dp.size()-2];`.
- mincostclimbingstairs: old line 19 `            return dp[dp.size()-2];`; expected new line 12 `            return dp[dp.size()-2];`; predicted new line 15 `            return dp[dp.size()-1];`.
- mincostclimbingstairs: old line 13 `            }`; expected new line -1 ``; predicted new line 9 `        }`.
- mincostclimbingstairs: old line 12 `                dp.push_back(dp[i-1] + cost[i]);`; expected new line -1 ``; predicted new line 8 `            dp.push_back(min(dp[i - 1], dp[i - 2]) + cost[i]);`.
- perfectsquares: old line 11 `                    m = min(c,m);`; expected new line 12 `                    m = c;`; predicted new line 11 `                    if(c < m){`.
- perfectsquares: old line 12 `                }`; expected new line 14 `                }`; predicted new line 13 `                    }`.

### Full eight-judge ensemble

- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- mincostclimbingstairs: old line 16 `            return dp[dp.size()-1];`; expected new line 15 `            return dp[dp.size()-1];`; predicted new line 12 `            return dp[dp.size()-2];`.
- mincostclimbingstairs: old line 19 `            return dp[dp.size()-2];`; expected new line 12 `            return dp[dp.size()-2];`; predicted new line 15 `            return dp[dp.size()-1];`.

### Full ensemble + movement

- calculator: old line 13 `    }`; expected new line 13 `    }`; predicted new line 16 `    }`.
- mincostclimbingstairs: old line 16 `            return dp[dp.size()-1];`; expected new line 15 `            return dp[dp.size()-1];`; predicted new line 12 `            return dp[dp.size()-2];`.
- mincostclimbingstairs: old line 19 `            return dp[dp.size()-2];`; expected new line 12 `            return dp[dp.size()-2];`; predicted new line 15 `            return dp[dp.size()-1];`.
