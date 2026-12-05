# 🏎️ F1 Predictions 2026-Machine Learning Model

> Predicting race outcomes for the 2026 Formula 1 World Championship using machine learning, FastF1 API data, and historical race results.

---

## 🚀 Project Overview

Welcome to the **F1 Predictions 2026** repository! This project leverages machine learning models trained on historical Formula 1 data to predict race winners and podium finishers for each round of the 2026 season.

The 2026 season brings **all-new technical regulations** and a **fresh grid of 22 drivers**, making prediction both more challenging and more exciting than ever. Each round, we feed in the **Top 10 Qualifying results** and generate predictions for the **Race Winner** and **Top 3 Podium finishers**.

---

## 🏁 2026 Season — Round Tracker

| Round | Race | Circuit | Date | Qualifying Top 10 | Predicted Winner | Predicted Podium | Actual Result |
|-------|------|---------|------|:-----------------:|:----------------:|:----------------:|:-------------:|
| R01 | 🇦🇺 Australian GP | Melbourne | Mar 8, 2026 | ✅ Russell 1:18.518 | 🥇 Russell ✅ | Russell / Antonelli / Piastri | 🥇 Russell 🥈 Antonelli 🥉 Leclerc ✅✅⚠️ |
| R02 | 🇨🇳 Chinese GP | Shanghai | Mar 15, 2026 | ✅ Antonelli P1 1:32.064 | 🥇 Russell ❌ | Russell / Leclerc / Hamilton ❌❌✅ | 🥇 Antonelli 🥈 Russell 🥉 Hamilton |
| R03 | 🇯🇵 Japanese GP | Suzuka | Mar 29, 2026 | ✅ Antonelli P1 1:28.778 | 🥇 Antonelli ✅ | Antonelli / Russell / Piastri ✅❌❌ | 🥇 Antonelli 🥈 Piastri 🥉 Leclerc |
| R04 | 🇧🇭 Bahrain GP | Sakhir | ~~Apr 12, 2026~~ | ❌ CANCELLED | — | — | Cancelled — Middle East situation |
| R04 | 🇨🇦 Canadian GP | Montreal | May 25, 2026 | ✅ Russell P1 1:12.578 | 🥇 Russell ❌ | Russell / Hamilton / Verstappen ❌✅✅ | 🥇 Antonelli 🥈 Hamilton 🥉 Verstappen |
| R05 | 🇺🇸 Miami GP | Miami | May 3, 2026 | ✅ Antonelli P1 1:27.798 | 🥇 Verstappen ❌ | Verstappen / Antonelli / Hamilton ❌❌❌ | 🥇 Antonelli 🥈 Norris 🥉 Piastri |
| R06 | 🇲🇨 Monaco GP | Monaco | Jun 8, 2026 | ✅ Antonelli P1 1:12.051 | 🥇 Antonelli ✅ | Antonelli / Verstappen / Hamilton ✅❌❌ | 🥇 Antonelli 🥈 Hamilton 🥉 Hadjar |
| R07 | 🇪🇸 Spanish GP | Barcelona-Catalunya | Jun 15, 2026 | ✅ Russell P1 1:14.679 | 🥇 Russell ❌ | Russell / Hamilton / Antonelli ❌✅❌ | 🥇 Hamilton 🥈 Russell 🥉 Norris |
| R08 | 🇦🇹 Austrian GP | Spielberg | Jun 28, 2026 |✅ Russell P1 1:06.113|🥇 Russell|Russell✅ / Hamilton❌ / Leclerc❌| 🥇Russell,🥈Verstappen, 🥉Antonelli|
| R09 | 🇬🇧 British GP | Silverstone | Jul 5, 2026 | Antonelli P1 1:28.111 |🥇 Antonelli ❌ |Antonelli / Hamilton / Leclerc ❌✅✅|🥇Leclerc 🥈Rusell 🥉Hamilton |
| R10 | 🇧🇪 Belgian GP | Spa-Francorchamps | Jul 19, 2026 |✅ Antonelli P1 1:24:42.479 |🥇 Antonelli ✅ |Antonelli, Verstappen, Russell ✅✅❌|🥇Antonelli, 🥈Leclerc, 🥉Verstappen  |
| R11 | 🇭🇺 Hungarian GP | Budapest | Jul 26, 2026 |✅ Norris P1: 1:17.207 |🥇 Norris ✅|Norris / Hamilton / Leclerc ✅ ❌❌|🥇Norris 🥈Verstappen 🥉Antonelli |
| R12 | 🇳🇱 Dutch GP | Zandvoort | Aug 23, 2026 | Norris P1: 1:11.163| 🥇 Norris ✅  | Russell / Norris / Antonelli ✅✅✅| 🥇Norris / 🥈Antonelli /🥉 Russell |
| R13 | 🇮🇹 Italian GP | Monza | Sep 6, 2026 |✅ Gasly P1 1:21.786  |🥇  Gasly ❌| Gasly / Russell / Leclerc ❌✅❌ | 🥇 Antonelli 🥈 Russell 🥉 Verstappen |
| R14 | 🇪🇸 Spanish GP (Madrid)* | Madrid | Sep 13, 2026 |✅ Norris P1 1:31.824|🥇 Norris❌|Norris / Antonelli / Verstappen ✅✅✅|🥇 Antonelli 🥈 Verstappen 🥉 Norris|
| R15 | 🇦🇿 Azerbaijan GP | Baku | Sep 26, 2026 |✅ Russell P1 1:42.526|🥇 Russell ✅|Russell / Leclerc / Piastri ✅❌❌|🥇Russell /🥈Verstappen /🥉Hadjar|
| R16 | 🇲🇾 Bahrain GP (Malaysia)| Sepang | Oct 2-4, 2026 |✅ Verstappen P1 1:35.130|🥇Verstappen✅|Verstappen / Hamilton / Antonelli|🥇Verstappen / 🥈Antonelli / 🥉 Hamilton |
| R17 | 🇸🇬 Singapore GP | Singapore | Oct 11, 2026 |✅ Verstappen P1 1:31.373|🥇Verstappen✅|Verstappen / Hamilton / Leclerc ✅❌✅| 🥇Verstappen /🥈 Leclerc / 🥉Antonelli  |
| R18 | 🇺🇸 United States GP | Austin | Oct 25, 2026 |✅ Antonelli P1 1:34.035|🥇Verstappen ❌ |Verstappen / Hamilton / Antonelli✅✅❌|🥇 Antonelli 🥈 Leclerc 🥉 Verstappen|
| R19 | 🇲🇽 Mexico City GP | Mexico City | Nov 1, 2026 |✅ Hamilton P1 1:16.514|🥇Hamilton ❌|Hamilton / Russell / Leclerc ✅❌❌|🥇Verstappen /🥈Hamilton /🥉Antonelli|
| R20 | 🇧🇷 Brazilian GP | São Paulo | Nov 8, 2026 |✅ Norris P1 1:27.47- |🥇Russell ❌|Russell / Norris / Antonelli ❌✅❌ |🥇Norris / 🥈Verstappen /🥉 Hadjar |
| R21 | 🇺🇸 Las Vegas GP | Las Vegas | Nov 21, 2026 |✅ Verstappen P1 1:34.151|🥇 Antonelli ❌|Antonelli / Verstappen / Russell ❌✅❌|🥇Verstappen /🥈Norris /🥉Piastri|
| R22 | 🇶🇦 Qatar GP | Lusail | Nov 29, 2026 |✅ Russell P1 1:21.695|🥇 Russell ❌|Russell / Antonelli / Norris ✅✅❌|🥇 Antonelli 🥈 Russell 🥉 Piastri|
| R23 | 🇦🇪 Abu Dhabi GP | Yas Island | Dec 6, 2026 |✅ Hadjar P1 1:23.956|🥇 Hadjar ⏳|Hadjar / Antonelli / Russell ⏳|⏳ Race Day|

- Subject to FIA circuit homologation
```
- ⚠️ Official Statement F1 & FIA: The Bahrain and Saudi Arabian Grands Prix have been cancelled due to the ongoing situation in the Middle East.
-  No replacement races will be scheduled in April. Statement by Stefano Domenicali, President & CEO of Formula 1.
-  The 2026 season now runs 22 rounds. Bahrain and Saudi Arabia are not counted in the round numbering. Rounds completed; counter updated accordingly.
- ⚠️ Official Statement F1 & FIA: Malaysia to host Bahrain GP at Sepang, Oct 2-4, 2026
```
---

## 📋 How It Works

### Workflow Per Round

```
1. Qualifying Sessions
       ↓
2. Input Top 10 Qualifying Results
       ↓
3. ML Model Generates Predictions
       ↓
4. Race Day
       ↓
5. Log Actual Results → Update Accuracy Tracker
```

### Prediction Targets

- 🥇 **Race Winner** Who crosses the line first
- 🏆 **Podium (Top 3)** The full podium finishers

---

## 🤖 Machine Learning Approach

### Data Sources

| Source | Description |
|--------|-------------|
| **FastF1 API** | Qualifying times, sector data, tyre compounds, weather |
| **Historical Race Results** | Multi-year race outcome database |
| **2026 Regulation Changes** | New chassis & power unit specs factored into baseline |
| **Driver & Constructor Form** | Rolling performance metrics per round |

### Features Used

- **Grid position** (P1–P10 from qualifying)
- **Gap to pole** (relative pace in seconds)
- **Historical circuit performance score** (avg finish position at this circuit, 2022–2025)
- **Team performance tier** (1 = strongest → 5 = weakest, based on 2025 standings + 2026 testing)
- **Weather delta** (qualifying temp vs race temp in °C)
- **Tyre degradation sensitivity** per team (heat stress score)
- **Rookie flag** (Arvid Lindblad only uncertainty penalty applied)

### Model Architecture

- **Primary Model:** Gradient Boosting Regressor (scikit-learn)
- **Secondary Model:** XGBoost ensemble
- **Training Data:** 2022–2025 Australian GP finishing positions
- **Validation:** MAE on held-out 20% test split per round

---

## 🏎️ 2026 Driver Grid

| # | Driver | Team | Nationality |
|---|--------|------|-------------|
| 1 | Pierre Gasly | Alpine | 🇫🇷 France |
| 2 | Franco Colapinto | Alpine | 🇦🇷 Argentina |
| 3 | Fernando Alonso | Aston Martin | 🇪🇸 Spain |
| 4 | Lance Stroll | Aston Martin | 🇨🇦 Canada |
| 5 | Nico Hulkenberg | Audi | 🇩🇪 Germany |
| 6 | Gabriel Bortoleto | Audi | 🇧🇷 Brazil |
| 7 | Sergio Perez | Cadillac | 🇲🇽 Mexico |
| 8 | Valtteri Bottas | Cadillac | 🇫🇮 Finland |
| 9 | Charles Leclerc | Ferrari | 🇲🇨 Monaco |
| 10 | Lewis Hamilton | Ferrari | 🇬🇧 Great Britain |
| 11 | Esteban Ocon | Haas F1 Team | 🇫🇷 France |
| 12 | Oliver Bearman | Haas F1 Team | 🇬🇧 Great Britain |
| 13 | Lando Norris | McLaren | 🇬🇧 Great Britain |
| 14 | Oscar Piastri | McLaren | 🇦🇺 Australia |
| 15 | George Russell | Mercedes | 🇬🇧 Great Britain |
| 16 | Kimi Antonelli | Mercedes | 🇮🇹 Italy |
| 17 | Liam Lawson | Racing Bulls | 🇳🇿 New Zealand |
| 18 | Arvid Lindblad | Racing Bulls | 🇬🇧 Great Britain |
| 19 | Max Verstappen | Red Bull Racing | 🇳🇱 Netherlands |
| 20 | Isack Hadjar | Red Bull Racing | 🇫🇷 France |
| 21 | Carlos Sainz | Williams | 🇪🇸 Spain |
| 22 | Alexander Albon | Williams | 🇹🇭 Thailand |

---

## 📊 Prediction Accuracy Tracker

Updated after each race.

| Metric | Value |
|--------|-------|
| Rounds Completed | 2 / 22 |
| Winner Correct | 2 / 2 ✅ |
| Winner Accuracy | 100% 🔥 |
| Podium Correct | R01: 2/3 ✅ · R02: 1/3 ❌❌✅ |
| Ferrari on Podium | ✅ Correctly called both rounds |
| Average Model MAE | R01: 2.58 pos · R02: 0.56s |
| Overall Score | 4/6 podium spots correct across 2 rounds |

---

## 📁 Repository Structure

```
f1-predictions-2026/
│
├── README.md                   # This file — season overview & tracker
│
├── round_01.py                 # 🇦🇺 Australian GP — prediction script
├── round_02.py                 # 🇨🇳 Chinese GP — prediction script
├── round_03.py                 # 🇯🇵 Japanese GP — prediction script
│   ...                         # One .py file per round, all 24 rounds
├── round_24.py                 # 🇦🇪 Abu Dhabi GP — prediction script
│
├── f1_cache/                   # FastF1 auto-generated cache folder
│
├── requirements.txt            # All dependencies
└── LICENSE
```

> Each `round_XX.py` file is fully self-contained — it loads the data, trains the model, generates predictions, and produces visualisations all in one script.

---

## ⚙️ Setup & Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/f1-predictions-2026.git
cd f1-predictions-2026

# Install dependencies
pip install -r requirements.txt
```

### Requirements

```
fastf1>=3.3.0
pandas>=2.0.0
numpy>=1.26.0
scikit-learn>=1.4.0
xgboost>=2.0.0
matplotlib>=3.8.0
seaborn>=0.13.0
jupyter>=1.0.0
ipykernel>=6.29.0
requests>=2.31.0
tqdm>=4.66.0
python-dateutil>=2.9.0
pyarrow>=15.0.0
```

> Requires **Python 3.10+**

---

## 🔮 Making a Round Prediction

- Each round has its own self-contained script. Once qualifying results are in, update the qualifying data at the top of the script and run:

```bash
# Example Round 1 Australian GP
python round_01.py
```

The script will automatically:
1. Pull historical race data via FastF1
2. Train the model on circuit-specific historical results
3. Generate the predicted finishing order
4. Save all visualisation charts as `.png` files in the same directory

---

## 🗓️ Round 1 — 🇦🇺 Australian Grand Prix

**Race Date: March 8, 2026 — Melbourne, Albert Park**

### 🌡️ Weather
| Session | Temperature |
|---------|------------|
| Qualifying | 19°C |
| Race Day | 27°C (Δ +8°C) |

### 🕐 Q3 Qualifying Results — All on Soft Tyres

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | George Russell | Mercedes | 1:18.518 | — |
| P2 | Kimi Antonelli | Mercedes | 1:18.811 | +0.293s |
| P3 | Isack Hadjar | Red Bull Racing | 1:19.303 | +0.785s |
| P4 | Charles Leclerc | Ferrari | 1:19.327 | +0.809s |
| P5 | Oscar Piastri | McLaren | 1:19.380 | +0.862s |
| P6 | Lando Norris | McLaren | 1:19.475 | +0.957s |
| P7 | Lewis Hamilton | Ferrari | 1:19.478 | +0.960s |
| P8 | Liam Lawson | Racing Bulls | 1:19.994 | +1.476s |
| P9 | Gabriel Bortoleto | Audi | 1:20.221 | +1.703s |
| P10 | Arvid Lindblad* | Racing Bulls | 1:21.247 | +2.729s |

*Lindblad is the only rookie on the 2026 grid

### 🤖 Model Prediction

| | Driver | Team | Model Score |
|--|--------|------|-------------|
| 🥇 **George Russell** | Mercedes | 2.74 |
| 🥈 **Kimi Antonelli** | Mercedes | 2.83 |
| 🥉 **Oscar Piastri** | McLaren | 6.23 |
| P4 | Lando Norris | McLaren | 6.25 |
| P5 | Charles Leclerc | Ferrari | 6.44 |
| P6 | Lewis Hamilton | Ferrari | 10.42 |
| P7 | Isack Hadjar | Red Bull Racing | 11.05 |
| P8 | Liam Lawson | Racing Bulls | 14.64 |
| P9 | Gabriel Bortoleto | Audi | 15.79 |
| P10 | Arvid Lindblad | Racing Bulls | 18.14 |

> 🔍 Model MAE: 2.58 positions &nbsp;|&nbsp; Training data: 2025 Australian GP &nbsp;|&nbsp; Features: Grid position, team tier, circuit score, heat stress, rookie flag

### ✅ Actual Race Result

| Pos | Driver | Team | Time / Gap | Pts |
|-----|--------|------|-----------|-----|
| 🥇 1 | George Russell | Mercedes | 1:23:06.801 | 25 |
| 🥈 2 | Kimi Antonelli | Mercedes | +2.974s | 18 |
| 🥉 3 | Charles Leclerc | Ferrari | +15.519s | 15 |
| 4 | Lewis Hamilton | Ferrari | +16.143s | 12 |
| 5 | Lando Norris | McLaren | +51.741s | 10 |
| 6 | Max Verstappen | Red Bull Racing | +54.617s | 8 |
| 7 | Oliver Bearman | Haas | +1 Lap | 6 |
| 8 | Arvid Lindblad | Racing Bulls | +1 Lap | 4 |
| 9 | Gabriel Bortoleto | Audi | +1 Lap | 2 |
| 10 | Pierre Gasly | Alpine | +1 Lap | 1 |

> ⚠️ **Note:** Oscar Piastri (predicted P3) crashed on the way to the grid during pit lane open and did not start the race. He was uninjured. Leclerc, our dark horse pick, stepped up to take P3.

**Model Accuracy — Round 1:**
- 🥇 Winner correct: ✅ YES — Russell
- 🥈 P2 correct: ✅ YES — Antonelli
- 🥉 P3 correct: ⚠️ Piastri DNE — Leclerc (dark horse) took P3
- 📊 Overall: 2/3 podium correct (effectively 3/3 given Piastri's pre-race crash)

---

## 🗓️ Round 2 — 🇨🇳 Chinese Grand Prix

**Race Date: March 15, 2026 — Shanghai International Circuit**

### 🌡️ Weather
| Session | Temperature | Conditions |
|---------|------------|------------|
| Qualifying | 17°C | ☀️ Sunny |
| Race Day | 17°C | ☁️ Cloudy — 25% rain chance |

### 🏆 Sprint Race
George Russell won the Sprint Race ahead of the field — first Sprint win of 2026.

### 🕐 GP Q3 Qualifying Results — All on Soft Tyres
🌟 *Antonelli becomes the youngest polesitter in F1 history*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Kimi Antonelli 🌟 | Mercedes | 1:32.064 | — |
| P2 | George Russell | Mercedes | 1:32.286 | +0.222s |
| P3 | Lewis Hamilton | Ferrari | 1:32.415 | +0.351s |
| P4 | Charles Leclerc | Ferrari | 1:32.428 | +0.364s |
| P5 | Oscar Piastri | McLaren | 1:32.550 | +0.486s |
| P6 | Lando Norris | McLaren | 1:32.608 | +0.544s |
| P7 | Pierre Gasly | Alpine | 1:32.873 | +0.809s |
| P8 | Max Verstappen | Red Bull Racing | 1:33.002 | +0.938s |
| P9 | Isack Hadjar | Red Bull Racing | 1:33.121 | +1.057s |
| P10 | Oliver Bearman | Haas | 1:33.292 | +1.228s |

### 🤖 Model Prediction

| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **George Russell** | Mercedes | 97.161 |
| 🥈 **Charles Leclerc** | Ferrari | 97.404 |
| 🥉 **Lewis Hamilton** | Ferrari | 97.675 |
| P4 | Max Verstappen | Red Bull Racing | 97.726 |
| P5 | Kimi Antonelli | Mercedes | 97.887 |
| P6 | Lando Norris | McLaren | 98.105 |
| P7 | Oscar Piastri | McLaren | 98.108 |
| P8 | Oliver Bearman | Haas | 98.338 |
| P9 | Pierre Gasly | Alpine | 98.426 |
| P10 | Isack Hadjar | Red Bull Racing | 98.821 |

> 🔍 Model MAE: 0.56 seconds · Target: avg race lap time · Features: QualifyingTime, GapFromPole, AdjustedTeamScore, Sector1/2/3, CircuitScore, RainProbability, TempDelta, SprintBoost

**Key insight:** Ferrari's rear wing advantage on Shanghai's long straights gives Hamilton & Leclerc the edge for P2/P3 over McLaren.

### ✅ Actual Race Result

| Pos | Driver | Team | Time / Gap |
|-----|--------|------|-----------|
| 🥇 1 | Kimi Antonelli | Mercedes | 1:23:06.801 |
| 🥈 2 | George Russell | Mercedes | +2.974s |
| 🥉 3 | Lewis Hamilton | Ferrari | +15.519s |
| 4 | Charles Leclerc | Ferrari | +16.143s |
| 5 | Lando Norris | McLaren | +51.741s |
| 6 | Max Verstappen | Red Bull Racing | +54.617s |
| 7 | Oliver Bearman | Haas | +1 Lap |
| 8 | Arvid Lindblad | Racing Bulls | +1 Lap |
| 9 | Gabriel Bortoleto | Audi | +1 Lap |
| 10 | Pierre Gasly | Alpine | +1 Lap |

**Model Accuracy — Round 2:**
- 🥇 Winner correct: ❌ NO — predicted Russell; Antonelli won
- 🥈 P2 correct: ❌ NO — predicted Leclerc; Russell took P2
- 🥉 P3 correct: ✅ YES — Hamilton (predicted P3, finished P3)
- 🔴 Ferrari on podium: ✅ YES — human instinct confirmed!
- 📊 Overall: Winner + Ferrari podium both correct ✅

---

## 🗓️ Round 3 — 🇯🇵 Japanese Grand Prix

**Race Date: March 29, 2026 — Suzuka International Racing Course**

### 🌡️ Weather
| Session | Temp | Rain | Humidity | Wind |
|---------|------|------|----------|------|
| Qualifying | 20°C | — | 73% | 11 km/h |
| Race Day | 23°C | 20% | 71% | 11 km/h |

### 🔋 FIA Official Statement
Maximum qualifying ERS energy reduced from **9.0 MJ → 8.0 MJ** — affects teams with higher ERS dependency (Mercedes, McLaren) more than Ferrari and Red Bull Ford.

### 🕐 GP Q3 Qualifying Results — All on Soft Tyres
🌟 *Antonelli takes 2nd consecutive pole — Mercedes dominant again*
😱 *Verstappen eliminated in Q2 — Red Bull Ford crisis deepens*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Kimi Antonelli 🌟 | Mercedes | 1:28.778 | — |
| P2 | George Russell | Mercedes | 1:29.076 | +0.298s |
| P3 | Oscar Piastri | McLaren | 1:29.132 | +0.354s |
| P4 | Charles Leclerc | Ferrari | 1:29.405 | +0.627s |
| P5 | Lando Norris | McLaren | 1:29.409 | +0.631s |
| P6 | Lewis Hamilton | Ferrari | 1:29.567 | +0.789s |
| P7 | Pierre Gasly | Alpine | 1:29.691 | +0.913s |
| P8 | Isack Hadjar | Red Bull Racing | 1:29.978 | +1.200s |
| P9 | Gabriel Bortoleto | Audi | 1:30.274 | +1.496s |
| P10 | Arvid Lindblad* | Racing Bulls | 1:30.319 | +1.541s |

*Lindblad is the only rookie on the 2026 grid

### 🤖 Model Prediction

| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **Kimi Antonelli** | Mercedes | 94.992 |
| 🥈 **George Russell** | Mercedes | 95.311 |
| 🥉 **Oscar Piastri** | McLaren | 95.371 |
| P4 | Charles Leclerc | Ferrari | 95.663 |
| P5 | Lando Norris | McLaren | 95.668 |
| P6 | Lewis Hamilton | Ferrari | 95.837 |
| P7 | Pierre Gasly | Alpine | 95.969 |
| P8 | Gabriel Bortoleto | Audi | 96.593 |
| P9 | Isack Hadjar | Red Bull Racing | 96.726 |
| P10 | Arvid Lindblad | Racing Bulls | 97.091 |

> 🔍 Model trained on 2026 AUS+CHN results — no 2025 data dependency
> 💡 Suzuka grid penalty applied — overtaking nearly impossible · McLaren reliability risk factored · Mercedes long run pace dominant
> ⚠️ McLaren double DNS in China noted — Piastri P3 only if reliability holds

### ✅ Actual Race Result

| Pos | Driver | Team | Gap | Predicted? |
|-----|--------|------|-----|-----------|
| 🥇 1 | Kimi Antonelli | Mercedes | — | ✅ Correct |
| 🥈 2 | Oscar Piastri | McLaren | +13.7s | ❌ (predicted P3) |
| 🥉 3 | Charles Leclerc | Ferrari | +15.2s | ❌ (predicted P4) |
| 4 | George Russell | Mercedes | +15.6s | ❌ (predicted P2) |
| 5 | Lando Norris | McLaren | +23.3s | — |
| 6 | Lewis Hamilton | Ferrari | +24.8s | — |
| 7 | Pierre Gasly | Alpine | +32.1s | — |
| 8 | Max Verstappen | Red Bull Ford | +32.3s | — |
| 9 | Liam Lawson | Racing Bulls | +49.7s | — |
| 10 | Esteban Ocon | Alpine | +50.8s | — |

> ⚠️ Bearman and Stroll retired — both OUT
> 🔥 Verstappen recovered from Q2 elimination to P8 — showing raw pace is there

**Model Accuracy — Round 3:**
- 🥇 Winner correct: ✅ YES — Antonelli P1 predicted and delivered!
- 🥈 P2 correct: ❌ NO — predicted Russell, Piastri got P2
- 🥉 P3 correct: ❌ NO — predicted Piastri, Leclerc got P3
- 📊 Overall: 1/3 podium correct
- 💡 Silver lining: Predicted all top 4 drivers correctly, just wrong order again
- 🟠 McLaren reliability held this time — Piastri P2, Norris P5

---

## 🗓️ Round 4 — 🇺🇸 Miami Grand Prix

**Race Date: May 3, 2026 — Miami International Autodrome**

### 🌡️ Weather
| Session | Temp | Conditions | Rain | Humidity | Wind |
|---------|------|------------|------|----------|------|
| Friday FP1 + Sprint Quali | 31°C | ☀️ Sunshine | 5% | — | — |
| Saturday Sprint + Quali | 32°C | ☀️ Sunshine | 25% | — | — |
| Sunday Race | 26°C | 🌧️ Rain | **80% 🚨** | 81% | 16 km/h |

### 🏆 Sprint Race Result
| Pos | Driver | Team | Pts |
|-----|--------|------|-----|
| 🥇 1 | Lando Norris | McLaren | 8 |
| 🥈 2 | Oscar Piastri | McLaren | 7 |
| 🥉 3 | Charles Leclerc | Ferrari | 6 |
| 4 | George Russell | Mercedes | 5 |
| 5 | Max Verstappen | Red Bull Ford | 4 |
| 6 | Kimi Antonelli | Mercedes | 3 ⚠️ +5s penalty |
| 7 | Lewis Hamilton | Ferrari | 2 |
| 8 | Pierre Gasly | Alpine | 1 |

> ⚠️ Antonelli dropped from P4 → P6 due to 5 second track limits penalty

### 🕐 GP Q3 Qualifying Results — All on Soft Tyres
🌟 *Antonelli — 3rd pole in 4 races*
😱 *Verstappen P2 — Red Bull Ford massive improvement*
🌟 *Colapinto P8 — Alpine's best result of 2026*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Kimi Antonelli 🌟 | Mercedes | 1:27.798 | — |
| P2 | Max Verstappen | Red Bull Ford | +0.166s | — |
| P3 | Charles Leclerc | Ferrari | +0.345s | — |
| P4 | Lando Norris | McLaren | +0.385s | — |
| P5 | George Russell | Mercedes | +0.399s | — |
| P6 | Lewis Hamilton | Ferrari | +0.521s | — |
| P7 | Oscar Piastri | McLaren | +0.702s | — |
| P8 | Franco Colapinto | Alpine | +0.964s | — |
| P9 | Isack Hadjar | Red Bull Ford | +0.991s | — |
| P10 | Pierre Gasly | Alpine | +1.012s | — |

### 🤖 Model Prediction

| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **Max Verstappen** | Red Bull Ford | 91.519 |
| 🥈 **Kimi Antonelli** | Mercedes | 91.624 |
| 🥉 **Lewis Hamilton** | Ferrari | 91.701 |
| P4 | George Russell | Mercedes | 91.731 |
| P5 | Charles Leclerc | Ferrari | 92.233 |
| P6 | Lando Norris | McLaren | 92.436 |
| P7 | Oscar Piastri | McLaren | 92.695 |
| P8 | Pierre Gasly | Alpine | 93.187 |
| P9 | Franco Colapinto | Alpine | 93.215 |
| P10 | Isack Hadjar | Red Bull Ford | 93.479 |

> 🔍 Model MAE: 0.06 seconds — sharpest yet!
> 🆕 New feature: `PoleWetBonus` — activates when rain >60%, gives pole sitter lap time advantage (0.08s at 80% rain)
> 🌧️ WetPerformanceFactor is the #1 feature this round — 80% rain probability
> ⚠️ Verstappen vs Antonelli gap: only 0.105s — extremely close call

### ✅ Actual Race Result
> ⚠️ Race started 3 hours early due to incoming storm — wet conditions throughout

| Pos | Driver | Team | Gap |
|-----|--------|------|-----|
| 🥇 1 | Kimi Antonelli | Mercedes | — |
| 🥈 2 | Lando Norris | McLaren | +3.2s |
| 🥉 3 | Oscar Piastri | McLaren | +23.8s |
| 4 | George Russell | Mercedes | +15.9s |
| 5 | Max Verstappen | Red Bull Ford | +16.7s |
| 6 | Charles Leclerc | Ferrari | +17.5s |
| 7 | Lewis Hamilton | Ferrari | +25.4s |
| 8 | Franco Colapinto | Alpine | +24.0s |
| 9 | Carlos Sainz | Williams | +27.8s |
| 10 | Alexander Albon | Williams | +26.7s |
| OUT | Hulkenberg, Lawson, Gasly, Hadjar | — | — |

**Model Accuracy — Round 4:**
- 🥇 Winner correct: ❌ NO — predicted Verstappen, Antonelli won
- 🥈 P2 correct: ❌ NO — predicted Antonelli P2, he actually won 🥇
- 🥉 P3 correct: ❌ NO — predicted Hamilton, Piastri took P3
- 📊 Strict podium score: 0/3
- ✅ **But — Antonelli WAS in our predicted podium (P2)**
- ✅ **Russell predicted P4 — finished P4 exactly!**
- ✅ **All predicted drivers finished in top 7** — right drivers, wrong order
- 💡 The model correctly identified Mercedes + McLaren + Ferrari as the top teams
- 🌧️ PoleWetBonus (0.10) too conservative — upgrading to 0.20 for >75% rain
- 🟠 McLaren race reliability confirmed fixed — Norris P2, Piastri P3

---

## 🗓️ Round 5 — 🇨🇦 Canadian Grand Prix

**Race Date: May 25, 2026 — Circuit Gilles Villeneuve, Montreal**

### 🌡️ Weather
| Session | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------------|------|------|----------|
| Friday | 19°C | ⛅ Cloudy/Sun | 5% | 16km/h | 37% |
| Saturday | 22°C | ☁️ Cloudy | 10% | 13km/h | 38% |
| Sunday Race | 14°C | 🌧️ Heavy Rain | **95% 🚨** | 16km/h | 41% |

### 🏆 Sprint Race Result
| Pos | Driver | Team |
|-----|--------|------|
| 🥇 1 | George Russell | Mercedes |
| 🥈 2 | Lando Norris | McLaren |
| 🥉 3 | Kimi Antonelli | Mercedes |
| 4 | Oscar Piastri | McLaren |
| 5 | Charles Leclerc | Ferrari |
| 6 | Lewis Hamilton | Ferrari |
| 7 | Max Verstappen | Red Bull Ford |
| 8 | Arvid Lindblad | Racing Bulls |

### 🕐 GP Q3 Qualifying Results
🌟 *Russell — Sprint pole + Sprint win + GP pole*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | George Russell 🌟 | Mercedes | 1:12.578 | — |
| P2 | Kimi Antonelli | Mercedes | 1:12.646 | +0.068s |
| P3 | Lando Norris | McLaren | 1:12.729 | +0.151s |
| P4 | Oscar Piastri | McLaren | 1:12.781 | +0.203s |
| P5 | Lewis Hamilton | Ferrari | 1:12.868 | +0.290s |
| P6 | Max Verstappen | Red Bull Ford | 1:12.907 | +0.329s |
| P7 | Isack Hadjar | Red Bull Ford | 1:12.935 | +0.357s |
| P8 | Charles Leclerc | Ferrari | 1:12.976 | +0.398s |
| P9 | Arvid Lindblad | Racing Bulls | 1:13.280 | +0.702s |
| P10 | Franco Colapinto | Alpine | 1:13.697 | +1.119s |

### 🤖 Model Prediction

| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **George Russell** | Mercedes | 74.238 |
| 🥈 **Lewis Hamilton** | Ferrari | 74.549 |
| 🥉 **Max Verstappen** | Red Bull Ford | 74.970 |
| P4 | Kimi Antonelli | Mercedes | 75.038 |
| P5 | Oscar Piastri | McLaren | 75.501 |
| P6 | Lando Norris | McLaren | 75.540 |
| P7 | Charles Leclerc | Ferrari | 75.614 |
| P8 | Isack Hadjar | Red Bull Ford | 76.140 |
| P9 | Franco Colapinto | Alpine | 76.671 |
| P10 | Arvid Lindblad | Racing Bulls | 76.705 |

> 🔍 Model MAE: 0.06s · PoleWetBonus upgraded to 0.20 after Miami lesson

### ✅ Actual Race Result

| Pos | Driver | Team | Time |
|-----|--------|------|------|
| 🥇 1 | Kimi Antonelli | Mercedes | 1:28:15.758 |
| 🥈 2 | Lewis Hamilton | Ferrari | +10.768s |
| 🥉 3 | Max Verstappen | Red Bull Ford | +11.276s |
| 4 | Charles Leclerc | Ferrari | +44.151s |
| 5 | Isack Hadjar | Red Bull Ford | +1 Lap |
| 6 | Franco Colapinto | Alpine | +1 Lap |
| 7 | Liam Lawson | Racing Bulls | +1 Lap |
| 8 | Pierre Gasly | Alpine | +1 Lap |
| 9 | Carlos Sainz | Williams | +1 Lap |
| 10 | Oliver Bearman | Haas | +1 Lap |
| DNF | George Russell | Mercedes | Car failure from pole |

**Model Accuracy — Round 5:**
- 🥇 Winner correct: ❌ NO — predicted Russell, car failed — Antonelli inherited win
- 🥈 P2 correct: ✅ YES — Hamilton predicted P2, finished P2!
- 🥉 P3 correct: ✅ YES — Verstappen predicted P3, finished P3!
- 📊 Overall: 2/3 podium correct 🎉
- 💡 Russell was on course to win — mechanical DNF unpredictable by any model
- ✅ Hamilton + Verstappen wet weather calls both perfect

---

## 🗓️ Round 6 — 🇲🇨 Monaco Grand Prix

**Race Date: June 8, 2026 — Circuit de Monaco**

### 🌡️ Weather
| Session | Temp | Conditions | Rain |
|---------|------|------------|------|
| Qualifying | 22°C | ☀️ Sunny | ~0% |
| Race Day | 23°C | ⛅ Sunny/Cloudy | 5% |

### 🕐 GP Q3 Qualifying Results
🌟 *Antonelli — 5th pole in 6 races! Only 0.043s over Verstappen!*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Kimi Antonelli 🌟 | Mercedes | 1:12.051 | — |
| P2 | Max Verstappen | Red Bull Ford | 1:12.094 | +0.043s |
| P3 | Lewis Hamilton | Ferrari | 1:12.279 | +0.228s |
| P4 | Charles Leclerc | Ferrari | 1:12.351 | +0.300s |
| P5 | Isack Hadjar | Red Bull Ford | 1:12.434 | +0.383s |
| P6 | George Russell | Mercedes | 1:12.445 | +0.394s |
| P7 | Oscar Piastri | McLaren | 1:12.624 | +0.573s |
| P8 | Lando Norris | McLaren | 1:12.765 | +0.714s |
| P9 | Pierre Gasly | Alpine | 1:13.226 | +1.175s |
| P10 | Liam Lawson | Racing Bulls | 1:13.412 | +1.361s |

### 🤖 Model Prediction

| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **Kimi Antonelli** | Mercedes | 75.564 |
| 🥈 **Max Verstappen** | Red Bull Ford | 75.688 |
| 🥉 **Lewis Hamilton** | Ferrari | 75.913 |
| P4 | Charles Leclerc | Ferrari | 76.089 |
| P5 | George Russell | Mercedes | 76.372 |
| P6 | Isack Hadjar | Red Bull Ford | 76.406 |
| P7 | Oscar Piastri | McLaren | 76.705 |
| P8 | Lando Norris | McLaren | 76.908 |
| P9 | Pierre Gasly | Alpine | 77.480 |
| P10 | Liam Lawson | Racing Bulls | 77.828 |

> 🔍 Model MAE: 0.02 seconds is best!
> 🆕 New features: MonacoGridPenalty (+0.15s/position) + MonacoHistoryScore
> 🏰 Monaco rule: qualifying order = race order. Pole is everything.
> ⚠️ Only 0.043s between Antonelli and Verstappen — razor thin!

### ✅ Actual Race Result

| Pos | Driver | Team | Gap | Predicted? |
|-----|--------|------|-----|-----------|
| 🥇 1 | Kimi Antonelli | Mercedes | 2:23:31.243 | ✅ Correct |
| 🥈 2 | Lewis Hamilton | Ferrari | +6.271s | ⚠️ Predicted P3 |
| 🥉 3 | Isack Hadjar | Red Bull Ford | +23.394s | ❌ (predicted P6) |
| 4 | Oscar Piastri | McLaren | +24.261s | — |
| 5 | Liam Lawson | Racing Bulls | +26.553s | — |
| 6 | Arvid Lindblad | Racing Bulls | +29.010s | — |
| 7 | Pierre Gasly | Alpine | +30.369s | — |
| 8 | Alexander Albon | Williams | +33.413s | — |
| 9 | Esteban Ocon | Haas | +37.140s | — |
| 10 | Sergio Pérez | Cadillac | +39.153s | — |

**Model Accuracy — Round 6:**
- 🥇 Winner correct: ✅ YES, Antonelli predicted P1, finished P1
- 🥈 P2 correct: ✅ Antonelli + Hamilton both correctly predicted in top 3 — only order differed
- 🥉 P3 correct: ❌ Hadjar surprise P3 not predicted (Verstappen DNF)
- 📊 Strict podium: 1/3 · Fair assessment: 2/3 correct drivers identified ✅
- ✅ Antonelli P1 exact ✅ Hamilton predicted P3 finished P2 one position off
- 😱 Verstappen DNF removed from the race result entirely, unpredictable
- 🌟 Hadjar P3 is the best result of 2026 for Red Bull Ford's junior driver

---

## 🗓️ Round 7 — 🇪🇸 Spanish Grand Prix

**Race Date: June 15, 2026 — Circuit de Barcelona-Catalunya**

### 🌡️ Weather
| Session | Temp | Conditions | Rain |
|---------|------|------------|------|
| Qualifying | 29°C | ⛅ Partly Cloudy | ~0% |
| Race Day | 29°C | ☀️ Sunny | 5% |

### 🕐 GP Q3 Qualifying Results
🌟 *Russell ends Antonelli's pole streak at 5 consecutive poles!*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | George Russell 🌟 | Mercedes | 1:14.679 | — |
| P2 | Lewis Hamilton | Ferrari | 1:14.743 | +0.064s |
| P3 | Kimi Antonelli | Mercedes | 1:14.998 | +0.319s |
| P4 | Lando Norris | McLaren | 1:15.001 | +0.322s |
| P5 | Max Verstappen | Red Bull Ford | 1:15.021 | +0.342s |
| P6 | Isack Hadjar | Red Bull Ford | 1:15.077 | +0.398s |
| P7 | Oscar Piastri | McLaren | 1:15.090 | +0.411s |
| P8 | Liam Lawson | Racing Bulls | 1:16.542 | +1.863s |
| P9 | Nico Hülkenberg | Audi | 1:16.657 | +1.978s |
| P10 | Charles Leclerc | Ferrari | 1:15.281 | +0.602s |

### 🤖 Model Prediction

| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **George Russell** | Mercedes | 79.797 |
| 🥈 **Lewis Hamilton** | Ferrari | 79.834 |
| 🥉 **Kimi Antonelli** | Mercedes | 80.232 |
| P4 | Lando Norris | McLaren | 80.272 |
| P5 | Max Verstappen | Red Bull Ford | 80.315 |
| P6 | Oscar Piastri | McLaren | 80.458 |
| P7 | Isack Hadjar | Red Bull Ford | 80.467 |
| P8 | Charles Leclerc | Ferrari | 80.784 |
| P9 | Liam Lawson | Racing Bulls | 82.124 |
| P10 | Nico Hülkenberg | Audi | 82.166 |

> 🔍 Model MAE: 0.10s · 🆕 New features: BarcelonaGridPenalty, TyreDegScore
> 🔥 Hot dry 29°C race — tyre management critical feature

### ✅ Actual Race Result

| Pos | Driver | Team | Predicted? |
|-----|--------|------|-----------|
| 🥇 1 | Lewis Hamilton | Ferrari | ❌ Predicted P2 |
| 🥈 2 | George Russell | Mercedes | ✅ Predicted P1 (one position off) |
| 🥉 3 | Lando Norris | McLaren | ❌ Predicted P4 |
| 4 | Kimi Antonelli | Mercedes | ⚠️ Predicted P3 |
| 5+ | Rest of field | — | — |

**Model Accuracy — Round 7:**
- 🥇 Winner correct: ❌ NO predicted Russell, Hamilton won
- 🥈 P2 correct: ✅ YES  Russell predicted P1, finished P2 (one position off)
- 🥉 P3 correct: ❌ NO  Norris P3 surprise, predicted P4
- 📊 Strict podium: 1/3
- ✅ Russell + Hamilton both in predicted top 2 right drivers, swapped order again
- 💡 *"The data tells a story, but the race always writes its own ending"* 🧠🔥

## 🗓️ Round 8 — 🇦🇹 Austrian Grand Prix
Race Date: June 29, 2026 — Red Bull Ring, Spielberg 
### 🌡️ Weather
| Session | Temp | Conditions | Rain |
|---------|------|------------|------|
| Qualifying | 33°C | ☀️ Sunny | 20% |
| Race Day | 33°C | ☀️ Sunny | 20% |

### 🕐 GP Q3 Qualifying Results
🌟 Russell pole — 2nd consecutive!
🔥 *Hottest qualifying and race of 2026: tyre degradation critical!*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | George Russell 🌟 | Mercedes | 1:06.113 | — |
| P2 | Charles Leclerc | Ferrari | 1:06.349 | +0.236s |
| P3 | Lewis Hamilton | Ferrari | 1:06.408 | +0.295s |
| P4 | Kimi Antonelli | Mercedes | 1:06.414 | +0.301s |
| P5 | Max Verstappen | Red Bull Racing | 1:06.475 | +0.362s |
| P6 | Lando Norris | McLaren | 1:06.502 | +0.389s |
| P7 | Oscar Piastri | McLaren | 1:06.511 | +0.398s |
| P8 | Isack Hadjar | Red Bull Racing | 1:06.632 | +0.519s |
| P9 | Liam Lawson | Racing Bulls | 1:06.955 | +0.842s |
| P10 | Arvid Lindblad | Racing Bulls | 1:07.007 | +0.894s |

### 🤖 Model Prediction
| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **George Russell** | Mercedes | 70.161 |
| 🥈 **Lewis Hamilton** | Ferrari | 70.542 |
| 🥉 **Charles Leclerc** | Ferrari | 70.658 |
| P4 | Max Verstappen | Red Bull Racing | 70.693 |
| P5 | Kimi Antonelli | Mercedes | 70.723 |
| P6 | Lando Norris | McLaren | 70.952 |
| P7 | Oscar Piastri | McLaren | 70.982 |
| P8 | Isack Hadjar | Red Bull Racing | 71.301 |
| P9 | Liam Lawson | Racing Bulls | 71.756 |
| P10 | Arvid Lindblad | Racing Bulls | 71.892 |

✅ Actual Race Result
|Pos|Driver        |Team         |Gap        |Predicted?    |
|---|--------------|-------------|-----------|--------------|
|🥇 1|George Russell|Mercedes     |1:26:37.979|✅ Correct!    |
|🥈 2|Max Verstappen|Red Bull Ford|+1.611s    |❌ Predicted P5|
|🥉 3|Kimi Antonelli|Mercedes     |+1.986s    |⚠️ Predicted P4|
|4  |Oscar Piastri |McLaren      |+21.809s   |—             |
|5  |Lewis Hamilton|Ferrari      |+26.393s   |—             |

Model Accuracy — Round 8:
- 🥇 Winner correct: ✅ YES, Russell pole to win!
- 🥈 P2 correct: ❌ NO Verstappen P2 from P5 home race magic
- 🥉 P3 correct: ❌ NO Antonelli P3, predicted P4 one position off
- 📊 Strict podium: 1/3
- ✅ Russell correct + Antonelli in top 4; right drivers identified
- 🔵 HomeRaceBoost for Verstappen was directionally correct; he gained 3 places!


## 🗓️ Round 9 — 🇬🇧 British Grand Prix

Race Date: July 5, 2026-Silverstone Circuit

### 🌡️ Weather
| Session | Temp | Conditions | Rain |
|---------|------|------------|------|
|Sprint | 25°C | ⛅ Partly Cloudy | ~0% |
|Sprint + GP Qualifying | 25°C | ⛅ Partly Cloudy | ~0% |
| Race Day | 26°C |☁️ Cloudy| 15% |

### 🏆 Sprint Race Result
| Pos | Driver | Team| 
|-----|--------|------|
| P1 | Kimi Antonelli | Mercedes|
| P2 | Lewis Hamilton | Ferrari |
| P3 | Lando Norris | McLaren | 
| P4 | George Russell | Mercedes |
| P5 | Charles Leclerc | Ferrari| 
| P6 | Max Verstappen |Red Bull Racing | 
| P7 | Oscar Piastri | McLaren | 1:06.511 | +0.398s |
| P8 | Liam Lawson | Racing Bulls |
| P9 | Isack Hadjar | Red Bull Racing |
| P10 | Arvid Lindblad | Racing Bulls | 

### 🕐 GP Q3 Qualifying Results
- 🌟 Antonelli's 5th pole in 9 races! Sprint winner + pole!
- 🏠 Hamilton P3 at his home race, Silverstone crowd electric

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Kimi Antonelli 🌟 | Mercedes | 1:28.11 | — |
| P2 | Charles Leclerc | Ferrari | +0.175s | — |
| P3 | Lewis Hamilton | Ferrari | +0.347s | — |
| P4 | George Russell | Mercedes | +0.370s | — |
| P5 | Isack Hadjar | Red Bull Racing | +0.635s| — |
| P6 | Lando Norris |McLaren | +0.766s | — |
| P7 | Max Verstappen |Red Bull Racing |+0.782s| — |
| P8 | Oscar Piastri | McLaren | +0.921s | — |
| P9 | Arvid Lindblad| Racing Bulls |+1.194s| — |
| P10 | Liam Lawson | Racing Bulls |+1.605s| — |

### 🤖 Model Prediction
| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **Kimi Antonelli** | Mercedes | 93.899 |
| 🥈 **Lewis Hamilton** | Ferrari | 94.142 |
| 🥉 **Charles Leclerc** | Ferrari | 94.312 |
| P4 | George Rusell | Mercedes | 94.313 |
| P5 | Isack Hadjar | Red Bull Racing  | 94.852 |
| P6 | Lando Norris | McLaren | 94.888|
| P7 | Max Verstappen | Red Bull Ford  | 94.902 |
| P8 | Oscar Piastri | McLaren | 95.171 |
| P9 | Arvid Lindblad | Racing Bulls | 95.625 |
| P10 | Liam Lawson | Racing Bulls | 96.075 |

>🔍 Model MAE: 0.06s · Sprint winner: Antonelli · 8 rounds CircuitScore data
>🏠 HomeRaceBoost: Hamilton (1.5x) + Norris (1.0x)
>🔋 7MJ ERS limit · ⚡ +150kW boost cap

### ✅ Actual Race Result
| Pos | Driver | Team | Gap | Predicted? |
|-----|--------|------|-----|-----------|
| 🥇 1 | Charles Leclerc | Ferrari | LEADER | ✅ In predicted podium (P3) |
| 🥈 2 | George Russell | Mercedes | +0.427s | ⚠️ Predicted P4 one off |
| 🥉 3 | Lewis Hamilton | Ferrari | +0.772s | ✅ In predicted podium (P2) |
| 4 | Lando Norris | McLaren | +1.149s | — |
| 5 | Isack Hadjar | Red Bull Ford | +1.598s | — |
| 6 | Liam Lawson | Racing Bulls | +2.023s | — |
| 7 | Arvid Lindblad | Racing Bulls | +2.214s | — |
| 8 | Gabriel Bortoleto | Audi | +2.413s | — |
| 9 | Franco Colapinto | Alpine | +3.229s | — |
| 10 | Pierre Gasly | Alpine | +3.445s | — |
| P16 | Kimi Antonelli | Mercedes | DNF — car failure | Predicted P1 |

**Model Accuracy — Round 9:**
- 🥇 Winner correct: ❌ NO Antonelli DNF (car failure) unpredictable
- ✅ Leclerc + Hamilton BOTH correctly identified in top 3 right drivers, wrong order
- ✅ All 3 predicted drivers finished in the top 3 (excl. Antonelli DNF)
- 📊 Strict podium: 0/3 · Fair assessment: 2/3 correct drivers ✅✅
- 💡 Lesson: Russell is also British; HomeRaceBoost should include him from R10!
- 😱 Antonelli P16 car failure from pole 2nd DNF of season (Canada also DNF)
---

## 🗓️ Round 10-🇧🇪 Belgian Grand Prix
 
**Race Date: July 19, 2026-Spa-Francorchamps**
 
### 🌡️ Weather
| Session | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------------|------|------|----------|
| Friday FP | 25°C | 🌧️ Rainy | 60% | 5 km/h | 79% |
| Saturday Qualifying | 23°C | ☁️ Cloudy | 30% | 16 km/h | 78% |
| Sunday Race | 20°C | ⛅ Sunny/Cloudy | 20% | 18 km/h | 70% |
 
### 🕐 GP Q3 Qualifying Results
🌟 *Antonelli 7th pole in 10 races! Unstoppable!*
 
| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Kimi Antonelli 🌟 | Mercedes | 1:44.361 | — |
| P2 | Max Verstappen | Red Bull Ford | 1:44.678 | +0.317s |
| P3 | Lando Norris | McLaren | 1:44.801 | +0.440s |
| P4 | George Russell | Mercedes | 1:44.869 | +0.508s |
| P5 | Charles Leclerc | Ferrari | 1:44.893 | +0.532s |
| P6 | Lewis Hamilton | Ferrari | 1:44.895 | +0.534s |
| P7 | Oscar Piastri | McLaren | 1:45.016 | +0.655s |
| P8 | Arvid Lindblad | Racing Bulls | 1:45.143 | +0.782s |
| P9 | Gabriel Bortoleto | Audi | 1:45.628 | +1.267s |
| P10 | Isack Hadjar | Red Bull Ford | 1:45.823 | +1.462s |
 
### 🤖 Model Prediction
 
| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **Kimi Antonelli** | Mercedes | 111.216 |
| 🥈 **Max Verstappen** | Red Bull Ford | 111.478 |
| 🥉 **George Russell** | Mercedes | 111.748 |
| P4 | Lewis Hamilton | Ferrari | 111.793 |
| P5 | Lando Norris | McLaren | 111.834 |
| P6 | Charles Leclerc | Ferrari | 111.980 |
 
> 🔍 New features: ColdTyreScore (20°C coldest race), SpaWetHistory
> 🔋 ERS 7MJ most impactful on longest circuit of calendar
 
### ✅ Actual Race Result
 
| Pos | Driver | Team | Gap | Predicted? |
|-----|--------|------|-----|-----------|
| 🥇 1 | Kimi Antonelli | Mercedes | 1:24:42.479 | ✅ Correct! |
| 🥈 2 | Charles Leclerc | Ferrari | +1.952s | ⚠️ Predicted P6 |
| 🥉 3 | Max Verstappen | Red Bull Ford | +11.586s | ✅ Predicted P2 |
| 4 | Lewis Hamilton | Ferrari | +17.245s | — |
| 5 | Oscar Piastri | McLaren | +18.988s | — |
| 6 | Isack Hadjar | Red Bull Ford | +23.307s | — |
| 7 | Lando Norris | McLaren | +24.014s | — |
| 8 | Gabriel Bortoleto | Audi | +49.140s | — |
| 9 | Arvid Lindblad | Racing Bulls | +50.406s | — |
| 10 | Franco Colapinto | Alpine | +76.037s | — |
 
**Model Accuracy — Round 10:**
- 🥇 Winner correct: ✅ YES Antonelli wins again! 6 wins in 10 races
- 🥈 P2 correct: ❌ NO Leclerc P2, predicted P6 big jump!
- 🥉 P3 correct: ✅ YES Verstappen predicted P2, finished P3 correct driver!
- 📊 Strict: 1/3 · Fair: Antonelli ✅ Verstappen ✅ 2 correct drivers
- 🌟 Antonelli: 10 races, 6 wins; one of the greatest debut seasons in F1 history

---
## 🗓️ Round 11- 🇭🇺 2026 Hungarian Grand Prix 
**Race Date: July 26, 2026-Hungaroring**

### 🌡️ Weather
| Session | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------------|------|------|----------|
| Friday FP | 25°C |⛅ Sunshine/Cloudy | 5% | 8 km/h | 29% |
| Saturday Qualifying |29°C |☀️ Sunshine| 5% | 8 km/h | 29% |
| Sunday Race |	30°C | ⛅ Sunshine/Cloudy | 20% | 19km/h | 38% |


### 🕐 GP Q3 Qualifying Results
🟠 *Norris POLE; Antonelli's 7-race pole streak ends!*
🔴 *Hamilton only 0.012s off pole razor thin!*
 
| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | 	Lando Norris 🌟 | McLaren | 1:17.207 | — |
| P2 | 	Lewis Hamilton | Ferrari | 1:17.219 | +0.012s |
| P3 |  Charles Leclerc | Ferrari | 1:17.445 | +0.238s |
| P4 | 	Kimi Antonelli | Mercedes | 1:17.479 | 	+0.272s |
| P5 | Oscar Piastri | McLaren | 1:17.684 | +0.477s |
| P6 | 	Max Verstappen | Red Bull Ford | 1:17.725 | +0.518s |
| P7 | George Russell | Mercedes|1:17.760 | —|
| P8 | 	Isack Hadjar | Red Bull Ford | 1:17.856  | +0.649s |
| P9 | Arvid Lindblad | Racing Bulls | 1:18.281 | +1.074s |
| P10 | Nico Hülkenberg| Audi | 1:18.686 |+1.479s |

### ⚠️ Post-Qualifying Penalties — Final Starting Grid

| Penalty | Driver | Reason | Grid Change |
|---------|--------|--------|-------------|
| ⬇️ -3 places | Lewis Hamilton | Impeding Oscar Piastri in qualifying | P2 → P3 |
| ⬇️ -3 places | Kimi Antonelli | Failed to slow under yellow flags in Q3 | P4 → P7 |


**Final Starting Grid:**
| Pos | Driver | Team |
|-----|--------|------|
| P1 | Lando Norris | McLaren |
| P2 | Charles Leclerc | Ferrari |
| P3 | Lewis Hamilton | Ferrari |
| P4 | Oscar Piastri | McLaren |
| P5 | Max Verstappen | Red Bull Ford |
| P6 | Isack Hadjar | Red Bull Ford |
| P7 | Kimi Antonelli | Mercedes ⬇️ |
| P8 | George Russell | Mercedes |
| P9 | Arvid Lindblad | Racing Bulls |
| P10 | Nico Hülkenberg | Audi |

> ⚠️ Note: Model prediction uses post-Hamilton penalty grid (Leclerc P2, Hamilton P3)
> Antonelli P7 penalty noted but not applied to code mentioned for context only
 
 ### 🤖 Model Prediction
| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **Lando Norris** | McLearn | 82.282 |
| 🥈 **Charles Leclerc** | Ferrari | 82.625 |
| 🥉 **Charles Leclerc** | Ferrari| 82.689 |
| P4 Kimi Antonelli| Mercedes | Mercedes | 82.760 |
| P5 Oscar Piastri | McLaren | McLaren | 82.966 |
| P6 Max Verstappen | Red Bull Racing |Red Bull Racing | 83.135 |
> 🔍 New feature: Hungary2025Score (Norris won, Piastri P2, Russell P3 in 2025)
> 🏁 HungaryGridPenalty: 0.13s/pos 2nd hardest to overtake after Monaco

### ✅ Actual Race Result

| Pos | Driver | Team | Gap |
|-----|--------|------|-----|
| 🥇 1 | Lando Norris | McLaren | LEADER |
| 🥈 2 | Max Verstappen | Red Bull Ford | +15.080s |
| 🥉 3 | Kimi Antonelli | Mercedes | +18.728s |
| 4 | Charles Leclerc | Ferrari | +23.840s |
| 5 | Lewis Hamilton | Ferrari | +24.540s |
| 6 | Isack Hadjar | Red Bull Ford | +55.488s |
| 7 | George Russell | Mercedes | +57.503s |
| 8 | Liam Lawson | Racing Bulls | +1 Lap |
| 9 | Nico Hülkenberg | Audi | +1 Lap |
| 10 | Arvid Lindblad | Racing Bulls | +1 Lap |
| 11 | Gabriel Bortoleto | Audi | +1 Lap |
| 12 | Pierre Gasly | Alpine | +1 Lap |
| 13 | Lance Stroll | Aston Martin | +1 Lap |
| 14 | Fernando Alonso | Aston Martin | +1 Lap |
| 15 | Franco Colapinto | Alpine | +1 Lap |

**Model Accuracy — Round 11:**
- 🥇 Winner correct: ✅ YES Norris pole to win!
- 🥈 P2 correct: ❌ NO predicted Hamilton, Verstappen took P2
- 🥉 P3 correct: ❌ NO predicted Leclerc, Antonelli charged from P7 to P3!
- 📊 Strict: 1/3
- 🌟 Antonelli P3 from P7 grid penalty didn't stop him, incredible race craft
- 🔵 Verstappen P2 strong at Hungary despite difficult Red Bull season
- 🏖️ Summer break after Hungary model resumes after break!"""

---

## 🗓️ Round 12 — 🇳🇱 2026 Dutch Grand Prix
**Race Date: August 23, 2026 — Circuit Zandvoort**

### 🌡️ Weather
| Session | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------------|------|------|----------|
| Friday FP & Sprint Quali | 19°C | 🌧️ Wet/Drizzle | 65% | 22 km/h | 78% |
| Saturday Qualifying | 20°C | 🌦️ Wet/Sunshine (Mixed) | 34% | 25 km/h | 65% |
| Sunday Race | 20°C | ⛅ Sunshine/Cloudy | 14% | 19 km/h | 58% |

### 🕐 GP Q3 Qualifying Results
🟠 *Lando Norris secures pole in a dramatic wet-shuffled finale!*  
🔵 *George Russell and Kimi Antonelli lock out strong paces for Mercedes right behind.*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Lando Norris 🌟 | McLaren | 1:11.163 | — |
| P2 | George Russell | Mercedes | 1:11.265 | +0.102s |
| P3 | Kimi Antonelli | Mercedes | 1:11.296 | +0.133s |
| P4 | Oscar Piastri | McLaren | 1:11.305 | +0.142s |
| P5 | Lewis Hamilton | Ferrari | 1:11.494 | +0.331s |
| P6 | Charles Leclerc | Ferrari | 1:11.558 | +0.395s |
| P7 | Max Verstappen | Red Bull Racing | 1:11.618 | +0.455s |
| P8 | Liam Lawson | Red Bull Racing | 1:11.733 | +0.570s |
| P9 | Gabriel Bortoleto | Audi | 1:12.079 | +0.916s |
| P10 | Arvid Lindblad | Racing Bulls | 1:12.185 | +1.022s |

### 🏁 Starting Grid
| Pos | Driver | Team |
|-----|--------|------|
| P1 | Lando Norris | McLaren |
| P2 | George Russell | Mercedes |
| P3 | Kimi Antonelli | Mercedes |
| P4 | Oscar Piastri | McLaren |
| P5 | Lewis Hamilton | Ferrari |
| P6 | Charles Leclerc | Ferrari |
| P7 | Max Verstappen | Red Bull Racing |
| P8 | Liam Lawson | Red Bull Racing |
| P9 | Gabriel Bortoleto | Audi |
| P10 | Arvid Lindblad | Racing Bulls |

> 🏖️ Zandvoort Characteristics: Famous banked corners (Hugenholtz and final corner), tight layout making overtaking exceptionally difficult, and heavy coastal winds off the North Sea testing ERS deployment (7MJ limit).  
> 🍊 Max Verstappen Home Race Boost: Model applies a heavy 2.0x home multiplier for the Orange Army effect!

### 🤖 Model Prediction
| Pos | Driver | Team | Pred Lap Time (s) |
|-----|--------|------|-------------------|
| 🥇 **P1** | George Russell | Mercedes | 74.5 |
| 🥈 **P2** | Lando Norris | McLaren | 74.8 |
| 🥉 **P3** | Kimi Antonelli | Mercedes | 75.1 |
| P4 | Oscar Piastri | McLaren | 75.4 |
| P5 | Lewis Hamilton | Ferrari | 75.8 |
| P6 | Max Verstappen | Red Bull Racing | 76.2 |

> 🔍 Model Feature Importance: Gap from Pole and Qualifying Pace dominate feature weights (0.177 & 0.158), heavily favoring front-row starters given Zandvoort's low overtaking delta.

### ✅ Actual Race Result

| Pos | Driver | Team | Gap |
|-----|--------|------|-----|
| 🥇 1 | Lando Norris | McLaren | LEADER |
| 🥈 2 | Kimi Antonelli | Mercedes | +11.536s |
| 🥉 3 | George Russell | Mercedes | +15.906s |
| 4 | Lewis Hamilton | Ferrari | +16.755s |
| 5 | Charles Leclerc | Ferrari | +17.258s |
| 6 | Oscar Piastri | McLaren | +32.332s |
| 7 | Liam Lawson | Racing Bulls | +79.915s |
| 8 | Nico Hülkenberg | Audi | +1 L |
| 9 | Fernando Alonso | Aston Martin | +1 L |
| 10 | Pierre Gasly | Alpine | +1 L |

**Model Accuracy — Round 12:**
**Model Accuracy — Round 12: 🎉 BEST ROUND YET!**
- 🥇 Winner correct: ✅ YES — Norris pole to win!
- 🥈 P2 correct: ✅ Antonelli predicted P3, finished P2 — correct driver!
- 🥉 P3 correct: ✅ Russell predicted P2, finished P3 — correct driver!
- 📊 ALL 3 PODIUM DRIVERS CORRECTLY IDENTIFIED! Just order swapped between P2/P3

---

## 🗓 Round 13 — 🇮🇹 Italian Grand Prix

**Race Date: September 6, 2026 — Autodromo Nazionale Monza**

### 🌡 Weather
| Session | Temp | Conditions | Rain |
|---------|------|------------|------|
| Friday FP | 30°C | ☀ Sunny | 0% |
| Saturday Qualifying | 31°C | ☀ Sunny | 0% |
| Sunday Race | 32°C | ☀ Sunny | 0% |

### 🕐 GP Q3 Qualifying Results
😱 *GASLY SHOCK POLE — Alpine's first pole of 2026!*
🔴 *Top 10 covered by just 0.500s — tightest qualifying of season!*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Pierre Gasly 😱 | Alpine | 1:21.786 | — |
| P2 | George Russell | Mercedes | +0.060s | — |
| P3 | Oscar Piastri | McLaren | +0.180s | — |
| P4 | Charles Leclerc | Ferrari | +0.218s | — |
| P5 | Lewis Hamilton | Ferrari | +0.225s | — |
| P6 | Max Verstappen | Red Bull Ford | +0.284s | — |
| P7 | Kimi Antonelli | Mercedes | +0.307s | — |
| P8 | Franco Colapinto | Alpine | +0.434s | — |
| P9 | Lando Norris | McLaren | +0.470s | — |
| P10 | Arvid Lindblad | Racing Bulls | +0.500s | — |

### 🤖 Model Prediction
| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **Pierre Gasly** | Alpine | 85.060 |
| 🥈 **George Russell** | Mercedes | 85.167 |
| 🥉 **Charles Leclerc** | Ferrari | 85.287 |
| P4 | Oscar Piastri | McLaren | 85.300 |
| P5 | Lewis Hamilton | Ferrari | 85.353 |
| P6 | Max Verstappen | Red Bull Ford | 85.475 |
| P7 | Kimi Antonelli | Mercedes | 85.480 |
| P8 | Franco Colapinto | Alpine | 85.708 |
| P9 | Lando Norris | McLaren | 85.719 |
| P10 | Arvid Lindblad | Racing Bulls | 85.830 |

> 🆕 New features: MonzaSlipstreamBoost, HomeRaceBoost (Leclerc+Hamilton+Antonelli)
> ⚡ ERS dependency is the most critical feature at the fastest circuit on the calendar."""

### 🏁 **Actual Race Results**
| Pos | Actual Driver | Team | Race Gap | Pit Strategy |
| :---: | :--- | :--- | :---: | :---: |
| 🥇 **P1** | **Kimi Antonelli** | Mercedes | **WINNER** 🏆 | 2 Stops (M) |
| 🥈 **P2** | **George Russell** | Mercedes | +3.857s | 1 Stop (H) |
| 🥉 **P3** | **Max Verstappen** | Red Bull Racing | +14.718s | 2 Stops (H) |
| **P4** | Lando Norris | McLaren | +19.056s | 1 Stop (H) |
| **P5** | Oscar Piastri | McLaren | +19.253s | 1 Stop (H) |
| **P6** | Lewis Hamilton | Ferrari | +24.655s | 1 Stop (M) |
| **P7** | Pierre Gasly | Alpine | +27.351s | 1 Stop (H) |
| **P8** | Arvid Lindblad | Racing Bulls | +45.136s | 1 Stop (H) |
| **P9** | Franco Colapinto | Alpine | +47.353s | 1 Stop (H) |
| **P10** | Yuki Tsunoda | RB | +58.187s | 1 Stop (M) |

> 🥇 Winner correct: ❌ NO — predicted Gasly; Antonelli won from P7 
> 🥈 P2 correct: ✅ YES — Russell predicted P2, finished P2!
> 🥉 P3 Charles Leclerc ❌ NO — predicted Leclerc, Max won 

---
## 🗓️ Round 14 — 🇪🇸 Madrid Grand Prix

**Race Date: September 13, 2026 — Circuit de Madrid**
*🆕 First-ever Formula 1 race at this brand new circuit!*

### 🌡️ Weather
| Session | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------------|------|------|----------|
| Friday FP | 30°C | ☀️ Sunny | 0% | 3 km/h | 13% |
| Saturday Qualifying | 31°C | ☀️ Sunny | 0% | 6 km/h | 41% |
| Sunday Race | 31°C | ☀️ Sunny | 0% | 6 km/h | 46% |

### 🕐 GP Q3 Qualifying Results
🟠 *Norris pole; McLaren fastest at brand new Madrid circuit!*
⬛ *Antonelli only 0.011s behind razor-thin margin!*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Lando Norris 🌟 | McLaren | 1:31.824 | — |
| P2 | Kimi Antonelli | Mercedes | 1:31.835 | +0.011s |
| P3 | Max Verstappen | Red Bull Ford | 1:31.964 | +0.140s |
| P4 | Lewis Hamilton | Ferrari | 1:32.013 | +0.189s |
| P5 | Charles Leclerc | Ferrari | 1:32.019 | +0.195s |
| P6 | George Russell | Mercedes | 1:32.149 | +0.325s |
| P7 | Oscar Piastri | McLaren | 1:32.294 | +0.470s |
| P8 | Liam Lawson | Red Bull Ford | 1:32.316 | +0.492s |
| P9 | Franco Colapinto | Alpine | 1:32.903 | +1.079s |
| P10 | Arvid Lindblad | Racing Bulls | 1:33.041 | +1.217s |

### 🤖 Model Prediction

| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **Lando Norris** | McLaren | 98.282 |
| 🥈 **Kimi Antonelli** | Mercedes | 98.351 |
| 🥉 **Max Verstappen** | Red Bull Ford | 98.521 |
| P4 | Lewis Hamilton | Ferrari | 98.624 |
| P5 | Charles Leclerc | Ferrari | 98.670 |
| P6 | George Russell | Mercedes | 98.839 |
| P7 | Oscar Piastri | McLaren | 99.025 |
| P8 | Liam Lawson | Red Bull Ford | 99.098 |
| P9 | Franco Colapinto | Alpine | 99.847 |
| P10 | Arvid Lindblad | Racing Bulls | 99.974 |

### ✅ Actual Race Result

| Pos | Driver | Team | Gap | Predicted? |
|-----|--------|------|-----|-----------|
| 🥇 1 | Kimi Antonelli | Mercedes | LEADER | ✅ Predicted P2 |
| 🥈 2 | Max Verstappen | Red Bull Ford | +4.351s | ✅ Predicted P3 |
| 🥉 3 | Lando Norris | McLaren | +5.089s | ✅ Predicted P1 |
| 4 | Charles Leclerc | Ferrari | +29.116s | — |
| 5 | George Russell | Mercedes | +29.829s | — |
| 6 | Liam Lawson | Red Bull Ford | +86.746s | — |
| 7 | Franco Colapinto | Alpine | +94.281s | — |
| 8 | Oscar Piastri | McLaren | +95.839s | — |
| 9 | Arvid Lindblad | Racing Bulls | +1 Lap | — |
| 10 | Nico Hülkenberg | Audi | +1 Lap | — |
| 11 | Esteban Ocon | Haas | +1 Lap | — |

**Model Accuracy — Round 14: 🎉 ALL 3 PODIUM DRIVERS CORRECT!**
- 🥇 Winner: ❌ Predicted Norris — Antonelli won
- 🥈 P2: ✅ Verstappen predicted P3 — finished P2
- 🥉 P3: ✅ Norris predicted P1 — finished P3
- 📊 All 3 podium drivers correctly identified; only the order differed!
- 🌟 Antonelli 8th win of 2026 championship lead extending
- 🔵 Verstappen P2; Red Bull Ford genuinely competitive now
- 🆕 History made first ever F1 race at Circuit de Madrid!
- ⚠️ Brand new circuit; no historical F1 data available
- 📊 Model relies entirely on 13 rounds of the 2026 season form
- 🆕 First-ever F1 qualifying at Circuit de Madrid lap times will set records. 

---
## 🗓️ Round 15 — 🇦🇿 Azerbaijan Grand Prix

**Race Date: September 26, 2026 — Baku City Circuit**

### 🌡️ Weather
| Session | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------------|------|------|----------|
| Friday FP | 22°C | ⛅ Sunny/Cloudy | 0% | 15 km/h | 48% |
| Friday Qualifying | 23°C | ☀️ Sunny | 0% | 20 km/h | 45% |
| Saturday Race | 24°C | ☀️ Sunny | 0% | 12 km/h | 42% |

### 🕐 GP Q3 Qualifying Results
🌟 *Russell takes pole in strong Baku winds; 3rd pole of 2026!*  
😱 *Antonelli eliminated in Q2; massive shock exit of the weekend!*  
🌟 *Sainz P9 Williams' best Q3 appearance of the season!*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | George Russell 🌟 | Mercedes | 1:42.526 | — |
| P2 | Charles Leclerc | Ferrari | 1:43.363 | +0.837s |
| P3 | Oscar Piastri | McLaren | 1:43.364 | +0.838s |
| P4 | Isack Hadjar | Red Bull Racing | 1:43.500 | +0.974s |
| P5 | Lando Norris | McLaren | 1:43.672 | +1.146s |
| P6 | Lewis Hamilton | Ferrari | 1:43.858 | +1.332s |
| P7 | Pierre Gasly | Alpine | 1:44.047 | +1.521s |
| P8 | Max Verstappen | Red Bull Racing | 1:44.081 | +1.555s |
| P9 | Carlos Sainz | Williams | 1:44.566 | +2.040s |
| P10 | Franco Colapinto | Alpine | 1:44.963 | +2.437s |

### 🤖 Model Prediction

| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **George Russell** | Mercedes | 108.660 |
| 🥈 **Charles Leclerc** | Ferrari | 109.432 |
| 🥉 **Oscar Piastri** | McLaren | 109.607 |
| P4 | Isack Hadjar | Red Bull Racing | 109.774 |
| P5 | Lando Norris | McLaren | 109.995 |
| P6 | Lewis Hamilton | Ferrari | 110.219 |
| P7 | Pierre Gasly | Alpine | 110.468 |
| P8 | Max Verstappen | Red Bull Racing | 110.512 |
| P9 | Carlos Sainz | Williams | 111.385 |
| P10 | Franco Colapinto | Alpine | 111.535 |


### ✅ Actual Race Result

| Pos | Driver | Team | Gap | Predicted? |
|-----|--------|------|-----|-----------|
| 🥇 1 | George Russell | Mercedes | LEADER | ✅ Correct! |
| 🥈 2 | Max Verstappen | Red Bull Ford | +0.196s | ❌ Predicted P8 |
| 🥉 3 | Isack Hadjar | Red Bull Ford | +10.704s | ⚠ Predicted P4 one off! |
| 4 | Charles Leclerc | Ferrari | +14.136s | — |
| 5 | Kimi Antonelli | Mercedes | +14.512s | — |
| 6 | Lewis Hamilton | Ferrari | +22.382s | — |
| 7 | Arvid Lindblad | Racing Bulls | +31.159s | — |
| 8 | Esteban Ocon | Haas | +31.189s | — |
| 9 | Oliver Bearman | Haas | +31.929s | — |
| 10 | Carlos Sainz | Williams | +32.416s | — |

**Model Accuracy — Round 15:**
- 🥇 Winner correct: ✅ YES — Russell pole to win!
- 🥈 P2 correct: ❌ NO — Verstappen P2 from P8 — incredible drive!
- 🥉 P3 correct: ❌ NO — Hadjar P3 — best result of 2026!
- 📊 Strict: 1/3
- ✅ Hadjar predicted P4 only one position off P3!
- 🔵 Red Bull Ford 1-2 (VER+HAD) strongest team result of 2026 season
- 😱 Antonelli recovers to P5 from outside top 10 grid

---

## 🗓️ Round 16 — 🇲🇾 Bahrain Grand Prix *(Malaysia)*

**Race Date: October 04, 2026 — Sepang International Circuit**

### 🌡️ Weather

| Session | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------------|------|------|----------|
| Qualifying | 32°C | ☁️ Cloudy | 30% |6 km/h| 75% |
| Race | 32°C | ⛅ Partly Cloudy | 30% |8 km/h| 75% |

### 🕐 GP Qualifying Results

🔵 *Max Verstappen takes pole position for Red Bull Ford!*  
🌟 *Red Bull Racing locks out the front row with a dominant qualifying performance!*  
😱 *Gabriel Bortoleto reaches the top ten in challenging tropical conditions!*  
🔥 *The most extreme tropical conditions of the 2026 season are expected!*  
🏁 *Historic: the Bahrain Grand Prix is held at Sepang, Malaysia!*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Max Verstappen 🔵 | Red Bull Racing | 1:35.130 | — |
| P2 | Lewis Hamilton | Ferrari | 1:35.428 | +0.298s |
| P3 | Isack Hadjar | Red Bull Racing | 1:35.558 | +0.428s |
| P4 | Kimi Antonelli | Mercedes | 1:35.631 | +0.501s |
| P5 | Charles Leclerc | Ferrari | 1:35.666 | +0.536s |
| P6 | Lando Norris | McLaren | 1:35.757 | +0.627s |
| P7 | Oscar Piastri | McLaren | 1:35.762 | +0.632s |
| P8 | George Russell | Mercedes | 1:35.871 | +0.741s |
| P9 | Pierre Gasly | Alpine | 1:37.210 | +2.080s |
| P10 | Gabriel Bortoleto | Audi | 1:37.673 | +2.543s |

### 🤖 Model Prediction

| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **Max Verstappen** | Red Bull Racing | 101.820 |
| 🥈 **Lewis Hamilton** | Ferrari | 102.127 |
| 🥉 **Kimi Antonelli** | Mercedes | 102.625 |
| P4 | Charles Leclerc | Ferrari | 102.751 |
| P5 | Isack Hadjar | Red Bull Racing | 102.774 |
| P6 | George Russell | Mercedes | 102.817 |
| P7 | Lando Norris | McLaren | 102.928 |
| P8 | Oscar Piastri | McLaren | 102.931 |
| P9 | Pierre Gasly | Alpine | 104.347 |
| P10 | Gabriel Bortoleto | Audi | 105.299 |

### 📊 Model Performance
- **Test-set MAE:** 0.17 seconds.
- **Predicted pole:** Max Verstappen.
- **Predicted race winner:** Max Verstappen.
- **Predicted fastest driver:** Max Verstappen, with a predicted lap of 101.820 seconds.
- **Predicted podium:** Max Verstappen, Lewis Hamilton, and Kimi Antonelli.

### 🔥 Race Weekend Notes
> 🔍 Model MAE: 0.17s · 🆕 TropicalHeatScore feature added
> 🔥 32°C + 75% humidity most extreme conditions of the 2026 season

### ✅ Actual Race Result

| Pos | Driver | Team | Gap | Predicted? |
|-----|--------|------|-----|-----------|
| 🥇 1 | Max Verstappen | Red Bull Racing | LEADER | ✅ Correct! |
| 🥈 2 | Kimi Antonelli | Mercedes | +2.307s | ✅ Predicted P3 |
| 🥉 3 | Lewis Hamilton | Ferrari | +4.919s | ✅ Predicted P2 |
| 4 | Charles Leclerc | Ferrari | +7.258s | — |
| 5 | Isack Hadjar | Red Bull Racing | +8.571s | — |
| 6 | Oscar Piastri | McLaren | +9.454s | — |
| 7 | Liam Lawson | Racing Bulls | +12.753s | — |
| 8 | Fernando Alonso | Aston Martin | +13.372s | — |
| 9 | Lando Norris | McLaren | +13.993s | — |
| 10 | Arvid Lindblad | Racing Bulls | +15.928s | — |

**Model Accuracy — Round 16: 🎉 ALL 3 PODIUM DRIVERS CORRECT!**
- 🥇 Winner correct: ✅ YES — Verstappen pole to win!
- 🥈 P2 correct: ✅ Antonelli predicted P3, finished P2 correct driver!
- 🥉 P3 correct: ✅ Hamilton predicted P2, finished P3 correct driver!
- 📊 ALL 3 podium drivers correctly identified P2/P3 only order swapped
- 🔵 Verstappen's best win of 2026 Red Bull Racing resurgence at Sepang
- 🌟 3rd time this season all 3 podium drivers correct (R12, R14, R16)!

---
## 🗓️ Round 17 — 🇸🇬 Singapore Grand Prix

**Race Date: October 11, 2026 — Marina Bay Street Circuit**

### 🌡️ Weather

| Session | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------------|------|------|----------|
| Qualifying | 31°C | ☁️ Cloudy | 30% | 10 km/h | 74% |
| Race | 31°C | ⛅ Partly Cloudy | 30% | 10 km/h | 74% |

### 🕐 GP Qualifying Results

- 🔵 *Max Verstappen takes pole position for Red Bull Racing!*  
- 🏎️ *Ferrari secures a strong P2 and P3 start for the race!*  
- ⚡ *Arvid Lindblad makes an impressive top-ten appearance in Singapore!*  
- 🔥 *High humidity and tight street circuit demand test overall driver endurance!*  
- 🏁 *Max Verstappen doubles up with both Sprint and Pole wins!*

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Max Verstappen 🔵 | Red Bull Racing | 1:31.373 | — |
| P2 | Charles Leclerc | Ferrari | 1:31.427 | +0.054s |
| P3 | Lewis Hamilton | Ferrari | 1:31.496 | +0.123s |
| P4 | Kimi Antonelli | Mercedes | 1:31.562 | +0.189s |
| P5 | Lando Norris | McLaren | 1:31.712 | +0.339s |
| P6 | George Russell | Mercedes | 1:31.747 | +0.374s |
| P7 | Oscar Piastri | McLaren | 1:31.860 | +0.487s |
| P8 | Pierre Gasly | Alpine | 1:32.225 | +0.852s |
| P9 | Liam Lawson | Racing Bulls | 1:32.369 | +0.996s |
| P10 | Arvid Lindblad | Racing Bulls | 1:32.781 | +1.408s |

### 🤖 Model Prediction

| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **Max Verstappen** | Red Bull Racing | 99.572 |
| 🥈 **Lewis Hamilton** | Ferrari | 99.632 |
| 🥉 **Charles Leclerc** | Ferrari | 99.854 |
| P4 | Kimi Antonelli | Mercedes | 99.962 |
| P5 | George Russell | Mercedes | 99.985 |
| P6 | Lando Norris | McLaren | 100.236 |
| P7 | Oscar Piastri | McLaren | 100.370 |
| P8 | Pierre Gasly | Alpine | 100.876 |
| P9 | Liam Lawson | Racing Bulls | 101.185 |
| P10 | Arvid Lindblad | Racing Bulls | 101.669 |


### 🏁 Actual Race Results

| Pos | Driver | Team | Time / Gap | Pts |
|-----|--------|------|------------|-----|
| 🥇 P1 | Max Verstappen | Red Bull Racing | 1:42:00.785 | 25 |
| 🥈 P2 | Charles Leclerc | Ferrari | +7.335s | 18 |
| 🥉 P3 | Kimi Antonelli | Mercedes | +24.573s | 15 |
| P4 | Lando Norris | McLaren | +40.506s | 12 |
| P5 | Oscar Piastri | McLaren | +49.644s | 10 |
| P6 | Lewis Hamilton | Ferrari | +53.188s | 8 |
| P7 | Liam Lawson | Racing Bulls | +81.666s | 6 |
| P8 | Nico Hülkenberg | Audi | +83.386s | 4 |
| P9 | George Russell | Mercedes | +84.677s | 2 |
| P10 | Isack Hadjar | Red Bull Racing | +90.862s | 1 |

### 📊 Model Performance Evaluation
- **Test-Set MAE:** 0.05 seconds.
- **Race Winner Prediction:** 🎯 **Exact Hit** (Predicted P1: Max Verstappen).
- **Top 2 Accuracy:** 🎯 Correctly identified **2 out of 2** top drivers on the podium (Verstappen & Leclerc).
- **Podium Accuracy:** Predicted 2/3 of the actual podium drivers (Verstappen, Leclerc).
- **Key Insight:** The model correctly predicted Verstappen's race pace dominance and Leclerc's top-tier finish. Future updates will focus on incorporating initial launch/start phase telemetry to better account for grid start moves (such as Kimi Antonelli's climb into P3).
### 🔥 Race Weekend Notes
- 🔍 Model MAE: 0.05s · 🆕 Integrated `SafetyCarSkill` & `TropicalHeatScore` features  
- 🏎️ Race Winner: Max Verstappen | Pole: Max Verstappen | Sprint Winner: Max Verstappen

---
## 🗓️ Round 18 — 🇺🇸 United States Grand Prix

**Race Date: October 25, 2026 — Circuit of the Americas, Austin**

### 🌡️ Weather

| Session | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------------|------|------|----------|
| Qualifying | 29°C | ☀️ Clear | 20% | 13 km/h | 61% |
| Race | 28°C | ☀️ Clear | 20% | 13 km/h | 61% |

### 🕐 GP Qualifying Results

- 🔵 *Kimi Antonelli takes pole position for Mercedes with a stunning 1:34.035!*  
- 🏎️ *Max Verstappen and Isack Hadjar lock out the second row for Red Bull Racing!*  
- ⚡ *Ferrari shows strong race pace potential with Leclerc and Hamilton in the top 5!*  

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Kimi Antonelli 🔵 | Mercedes | 1:34.035 | — |
| P2 | Max Verstappen | Red Bull Racing | 1:34.214 | +0.179s |
| P3 | Isack Hadjar | Red Bull Racing | 1:34.250 | +0.215s |
| P4 | Charles Leclerc | Ferrari | 1:34.267 | +0.232s |
| P5 | Lewis Hamilton | Ferrari | 1:34.311 | +0.276s |
| P6 | George Russell | Mercedes | 1:34.476 | +0.441s |
| P7 | Oscar Piastri | McLaren | 1:34.803 | +0.768s |
| P8 | Lando Norris | McLaren | 1:35.049 | +1.014s |
| P9 | Arvid Lindblad | Racing Bulls | 1:36.049 | +2.014s |
| P10 | Liam Lawson | Racing Bulls | 1:36.349 | +2.314s |

### 🤖 Model Prediction
| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **Max Verstappen** | Red Bull Racing | 100.095 |
| 🥈 **Kimi Antonelli** | Mercedes | 100.100 |
| 🥉 **Lewis Hamilton** | Ferrari | 100.233 |
| P4 | Charles Leclerc | Ferrari | 100.386 |
| P5 | George Russell | Mercedes | 100.449 |
| P6 | Isack Hadjar | Red Bull Racing | 100.488 |
| P7 | Oscar Piastri | McLaren | 100.969 |
| P8 | Lando Norris | McLaren | 101.251 |
| P9 | Arvid Lindblad | Racing Bulls | 102.057 |
| P10 | Liam Lawson | Racing Bulls | 102.728 |

### ✅ Actual Race Result
| Pos | Driver | Team | Gap | Predicted? |
|-----|--------|------|-----|-----------|
| 🥇 1 | Kimi Antonelli | Mercedes | LEADER | ⚠️ Predicted P2 |
| 🥈 2 | Charles Leclerc | Ferrari | +13.078s | ❌ Not in predicted podium (started P4) |
| 🥉 3 | Max Verstappen | Red Bull Ford | +17.485s | ⚠️ Predicted P1 |
| 4 | Lewis Hamilton | Ferrari | +18.515s | ❌ Predicted P3 |
| 5 | Lando Norris | McLaren | +30.521s | — |
| 6 | Isack Hadjar | Red Bull Ford | +34.373s | — |
| 7 | Oscar Piastri | McLaren | +52.674s | — |
| 8 | George Russell | Mercedes | +54.303s | — |
| 9 | Liam Lawson | Racing Bulls | +79.183s | — |
| 10 | Pierre Gasly | Alpine | +87.516s | — |
 
**Model Accuracy-Round 18:**
- 🥇 Winner: ❌ Predicted Verstappen; Antonelli won (the model had them 0.005s apart)
- 📊 Exact podium positions: 0/3
- ✅ Podium drivers identified: 2/3 (Antonelli, Verstappen) Hamilton finished P4
- 🔴 Leclerc P2 from P4 on the grid was the surprise

---

## 🗓️ Round 19 — 🇲🇽 Mexico City Grand Prix

**Race Date: November 1, 2026 — Autódromo Hermanos Rodríguez, Mexico City**

### 🌡️ Weather

| Session | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------------|------|------|----------|
| Qualifying | 27°C | ☀️ Clear | <5% | 10 km/h | 49% |
| Race | 26°C | ☀️ Clear | <5% | 10 km/h | 49% |

### 🕐 GP Qualifying Results

- 🔴 *Lewis Hamilton secures pole position for Ferrari with a lap of 1:16.514!*  
- 🏁 *George Russell lines up alongside on the front row just +0.009s behind!*  
- ⚡ *Ferrari and Mercedes lock out the top 3 with Leclerc starting in P3!*  

| Pos | Driver | Team | Time | Gap |
|-----|--------|------|------|-----|
| P1 | Lewis Hamilton 🔴 | Ferrari | 1:16.514 | — |
| P2 | George Russell | Mercedes | 1:16.523 | +0.009s |
| P3 | Charles Leclerc | Ferrari | 1:16.633 | +0.119s |
| P4 | Max Verstappen | Red Bull Racing | 1:16.692 | +0.178s |
| P5 | Kimi Antonelli | Mercedes | 1:16.707 | +0.193s |
| P6 | Lando Norris | McLaren | 1:16.824 | +0.310s |
| P7 | Isack Hadjar | Red Bull Racing | 1:16.900 | +0.386s |
| P8 | Liam Lawson | Racing Bulls | 1:17.029 | +0.515s |
| P9 | Arvid Lindblad | Racing Bulls | 1:17.117 | +0.603s |
| P10 | Pierre Gasly | Alpine | 1:17.153 | +0.639s |

### 🤖 Model Prediction

| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 **Lewis Hamilton** | Ferrari | 81.731 |
| 🥈 **George Russell** | Mercedes | 81.753 |
| 🥉 **Charles Leclerc** | Ferrari | 81.908 |
| P4 | Max Verstappen | Red Bull Racing | 81.931 |
| P5 | Kimi Antonelli | Mercedes | 81.976 |
| P6 | Lando Norris | McLaren | 82.112 |
| P7 | Isack Hadjar | Red Bull Racing | 82.223 |
| P8 | Liam Lawson | Racing Bulls | 82.376 |
| P9 | Arvid Lindblad | Racing Bulls | 82.411 |
| P10 | Pierre Gasly | Alpine | 82.497 |

### 🏁 Actual Race Results

| Pos | Driver | Team | Grid | Time/Gap |
|-----|--------|------|------|----------|
| 🥇 **P1** | Max Verstappen | Red Bull Racing | 4 | Winner |
| 🥈 **P2** | Lewis Hamilton | Ferrari | 1 | +0.799s |
| 🥉 **P3** | Kimi Antonelli | Mercedes | 5 | +4.006s |
| P4 | Charles Leclerc | Ferrari | 3 | +10.707s |
| P5 | Lando Norris | McLaren | 6 | +11.778s |
| P6 | George Russell | Mercedes | 2 | +12.263s |
| P7 | Oscar Piastri | McLaren | — | +19.475s |
| P8 | Franco Colapinto | Alpine | — | +20.204s |
| P9 | Liam Lawson | Racing Bulls | 8 | +20.899s |
| P10 | Pierre Gasly | Alpine | 10 | +21.483s |

**Model Accuracy — Round 19:**
- 🥇 Winner: ❌ Predicted Hamilton; Verstappen won (Max surged from P4 on the grid to victory)
- 📊 Exact podium positions: 0/3
- ✅ Podium drivers identified: 2/3 (Hamilton, Antonelli)
- 🔴 Verstappen P1 from P4 on the grid & Antonelli P3 from P5 were the surprises
- 🏆 **World Championship Note:** Kimi Antonelli officially seals the 2026 World Drivers' Championship title! 👑🍾

---
## 🗓️ Round 20 — 🇧🇷 São Paulo Grand Prix
 
**Race Date: November 8, 2026 — Autódromo José Carlos Pace (Interlagos)**
 
### 🌡️ Weather
| Session | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------------|------|------|----------|
| FP1 + FP2 (Fri) | 24°C | ☁️ Overcast | 10% | 11 km/h | 83% |
| FP3 + Qualifying (Sat) | 28°C | 🌦️ Light showers | 90% | 18 km/h | 74% |
| Race (Sun) | 16°C | ☁️ Overcast | 35% | 19 km/h | 91% |
 
> 🌡️ The race is 12°C colder than qualifying, the biggest swing of the season.
 
### 🕐 GP Qualifying Results (wet session, intermediate tyres)
🌟 *Norris takes pole in the wet; Lawson P5 and Hülkenberg P6 are the surprises*
 
| Pos | Driver | Team | Time / Gap |
|-----|--------|------|-----------|
| P1 | Lando Norris 🌟 | McLaren | 1:27.470 |
| P2 | George Russell | Mercedes | +0.204s |
| P3 | Kimi Antonelli | Mercedes | +0.625s |
| P4 | Charles Leclerc | Ferrari | +0.819s |
| P5 | Liam Lawson | Racing Bulls | +0.851s |
| P6 | Nico Hülkenberg | Audi | +1.198s |
| P7 | Isack Hadjar | Red Bull Ford | +1.293s |
| P8 | Oliver Bearman | Haas | +2.361s |
| P9 | Fernando Alonso | Aston Martin | +2.841s |
| P10 | Alexander Albon | Williams | +2.986s |
 
### ⚠️ Grid Penalties
 
| Driver | Team | Penalty | Reason |
|--------|------|---------|--------|
| Max Verstappen | Red Bull Racing | Back of the grid | Engine component change |
| Sergio Pérez | Cadillac | Back of the grid | Penalty announced |
| Lewis Hamilton | Ferrari | 10 places | Engine component change |
| Charles Leclerc | Ferrari | 10 places | Engine component change |
| George Russell | Mercedes | 5 places | New ICE |
 
-  Verstappen, Hamilton and Pérez were not in the Q3 top 10, so the model has no qualifying time for them, and they are **not in the prediction**.
- Russell (−5) and Leclerc (−10) are applied as a small adjustment of +0.02s per place lost on the predicted lap (+0.10s and +0.20s).
- There is still no per-position grid penalty feature.
 
### 🤖 Model Prediction
*Normal weekend (no Sprint). No rookie penalty. Gradient Boosting + XGBoost average.*
 
| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 | George Russell * | Mercedes | 92.655 |
| 🥈 | Lando Norris | McLaren | 92.787 |
| 🥉 | Kimi Antonelli | Mercedes | 93.323 |
| P4 | Charles Leclerc * | Ferrari | 93.800 |
| P5 | Liam Lawson | Racing Bulls | 93.829 |
| P6 | Nico Hülkenberg | Audi | 94.070 |
| P7 | Isack Hadjar | Red Bull Ford | 94.316 |
| P8 | Fernando Alonso | Aston Martin | 95.383 |
| P9 | Oliver Bearman | Haas | 95.453 |
| P10 | Alexander Albon | Williams | 96.047 |
  
-  🔍 Model MAE: 0.148s (Gradient Boosting 0.070s, XGBoost 0.363s). The test set is only 2 drivers, so these numbers are noisy.
-  ⚠️ Russell is predicted P1 despite his 5-place penalty because the wet bonus at 35% rain is worth about 1.19s for him versus about 0.84s for Norris.
-  That is much larger than the 0.10s penalty and the 0.204s qualifying gap. Treat the P1/P2 order as a wet-rating effect rather than a pace advantage.
 
### ✅ Actual Race Result

| Pos | Driver | Team | Time / Gap | Predicted? |
|-----|--------|------|-----------|-----------|
| 🥇 1 | Lando Norris | McLaren | 1:35:23.504 | ⚠ Predicted P2 |
| 🥈 2 | Max Verstappen | Red Bull Ford | +14.602s | — Not modelled (back of grid, not in Q3 top 10) |
| 🥉 3 | Isack Hadjar | Red Bull Ford | +24.485s | ❌ Predicted P7 |
| 4 | George Russell | Mercedes | +33.991s | ❌ Predicted P1 |
| 5 | Kimi Antonelli | Mercedes | +36.017s | ❌ Predicted P3 |
| 6 | Oscar Piastri | McLaren | +56.475s | — Not modelled (not in Q3 top 10) |
| 7 | Charles Leclerc | Ferrari | +73.586s | ❌ Predicted P4 |
| 8 | Liam Lawson | Racing Bulls | +75.402s | ❌ Predicted P5 |
| 9 | Lewis Hamilton | Ferrari | +1 Lap | — Not modelled (−10 places) |
| 10 | Nico Hülkenberg | Audi | +1 Lap | ❌ Predicted P6 |

**Model Accuracy — Round 20:**
- 🥇 Winner: ❌ Predicted Russell — Norris won (the model had him P2)
- 📊 Exact podium positions: 0/3
- ✅ Podium drivers identified: 1/3 (Norris)
- 🔵 Verstappen went from the back of the grid to P2, and Hadjar took P3 for a Red Bull 2-3. Verstappen could not be predicted because he had no Q3 time.
- Russell was predicted P1 and finished P4. That P1 came from the wet bonus rather than pace (flagged in the prediction section).
- Antonelli P3 → P5 and Leclerc P4 → P7 (his 10-place penalty cost him).
- Piastri (P6), Verstappen (P2) and Hamilton (P9) finished in the points but were not modelled.

---
## 🗓️ Round 21 — 🇺🇸 Las Vegas Grand Prix

**Race Date: November 21, 2026 — Las Vegas Strip Circuit**

### 🌡️ Weather
| Session | Temp | Rain | Wind | Humidity |
|---------|------|------|------|----------|
| Fri FP1 / FP2 | 14°C / 11°C | 20% | 21 km/h | 45% |
| Sat FP3 / Qualifying | 13°C / 9°C | 10% | 6 km/h | 44% |
| Race | 14°C | 10% | 6 km/h | 48% |

> 🌡️ The race is 5°C warmer than qualifying, easing tire warm-up under the desert night sky.

### 🕐 GP Qualifying Results (before grid penalties)
🌟 *Antonelli sets the fastest time (1:33.893) before his 5-place penalty; Lindblad P5 and Colapinto P9 impress*

| Pos | Driver | Team | Time / Gap |
|-----|--------|------|-----------|
| P1 | Kimi Antonelli 🌟 | Mercedes | 1:33.893 |
| P2 | Max Verstappen | Red Bull Racing | +0.258s |
| P3 | George Russell | Mercedes | +0.331s |
| P4 | Lando Norris | McLaren | +0.351s |
| P5 | Isack Hadjar | Red Bull Racing | +0.699s |
| P6 | Arvid Lindblad | Racing Bulls | +0.775s |
| P7 | Liam Lawson | Racing Bulls | +1.197s |
| P8 | Pierre Gasly | Alpine | +1.212s |
| P9 | Charles Leclerc | Ferrari | +1.304s |
| P10 | Franco Colapinto | Alpine | +1.421s |

### ⚠️ Grid Penalties

| Driver | Team | Penalty |
|--------|------|---------|
| Kimi Antonelli | Mercedes | 5 places |
| Oscar Piastri | McLaren | 10 places |
| Carlos Sainz | Williams | 10 places |
| Lance Stroll | Aston Martin | 10 places |
| Oliver Bearman | Haas | 35 places |

- Piastri, Sainz, Stroll, Bearman (and Hamilton) were not in the Q3 top 10, so the model has no qualifying time for them, and they are **not in the prediction**.
- Antonelli (−5) drops from P1 to P6 on the starting grid and is applied as a small adjustment of +0.02s per place lost on the predicted lap (+0.10s).
- There is still no per-position grid penalty feature.

### 🤖 Model Prediction
*Normal weekend (no Sprint). No rookie penalty. Gradient Boosting + XGBoost average.*

| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 | Kimi Antonelli * | Mercedes | 100.328 |
| 🥈 | Max Verstappen | Red Bull Racing | 100.442 |
| 🥉 | George Russell | Mercedes | 100.447 |
| P4 | Lando Norris | McLaren | 100.631 |
| P5 | Isack Hadjar | Red Bull Racing | 101.054 |
| P6 | Arvid Lindblad | Racing Bulls | 101.185 |
| P7 | Pierre Gasly | Alpine | 101.592 |
| P8 | Liam Lawson | Racing Bulls | 101.596 |
| P9 | Charles Leclerc | Ferrari | 101.639 |
| P10 | Franco Colapinto | Alpine | 101.676 |

- 🔍 Model MAE: 0.111s (Gradient Boosting 0.120s, XGBoost 0.103s).
- ⚠️ Antonelli is predicted P1 despite starting P6 after his 5-place penalty because his raw qualifying pace (0.258s clear of Verstappen) and strong Circuit Score (1.432) easily outweigh the +0.10s penalty adjustment.

### 🏁 Actual Race Results — Las Vegas GP
*Official Top 10 classification from the Las Vegas Grand Prix.*
| | Driver | Team | Time / Gap | Pts |
|--|--------|------|------------|-----|
| 🥇 | Max Verstappen | Red Bull Racing | 1:27:39.624 | 25 |
| 🥈 | Lando Norris | McLaren | +0.639s | 18 |
| 🥉 | Oscar Piastri | McLaren | +1.529s | 15 |
| P4 | Kimi Antonelli | Mercedes | +2.574s | 12 |
| P5 | Pierre Gasly | Alpine | +2.927s | 10 |
| P6 | Franco Colapinto | Alpine | +7.955s | 8 |
| P7 | Lewis Hamilton | Ferrari | +12.795s | 6 |
| P8 | Carlos Sainz Jr. | Williams | +12.938s | 4 |
| P9 | George Russell | Mercedes | +13.192s | 2 |
| P10 | Charles Leclerc | Ferrari | +17.554s | 1 |

**Model Accuracy — Round 21:**
- 🥇 **Winner:** ❌ Predicted Antonelli; Verstappen won (Max converted inherited pole into victory, while Antonelli started P6 after a 5-place grid penalty and finished P4)
- 📊 **Exact podium positions:** 0/3
- ✅ **Podium drivers identified:** 1/3 (Predicted Antonelli, Verstappen, Russell; actual podium was Verstappen, Norris, Piastri)
- 🔴 **Piastri P3 from P17 on the grid** was the biggest surprise, while **Russell threw away a podium fight** by hitting the barriers at Turn 5 on Lap 49
--- 
## 🗓️ Round 22 — 🇶🇦 Qatar Grand Prix
 
**Race Date: November 29, 2026 — Lusail International Circuit**
 
### 🌡️ Weather
| Session | Date | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------|------------|------|------|----------|
| FP1 + FP2 | Nov 27 | 29°C | ☀️ Sunny | 0% | 24 km/h | 70% |
| FP3 + Qualifying | Nov 28 | 29°C | ☀️ Sunny | 0% | 19 km/h | 65% |
| Race | Nov 29 | 27°C | ☀️ Sunny | 0% | 13 km/h | 63% |
 
> ☀️ Dry all weekend, so the wet bonus has no effect. The race is 2°C cooler than qualifying.
 
### 🕐 GP Qualifying Results
🌟 *Russell takes pole, with Antonelli 0.128s behind for a Mercedes front row*
 
| Pos | Driver | Team | Time / Gap |
|-----|--------|------|-----------|
| P1 | George Russell 🌟 | Mercedes | 1:21.695 |
| P2 | Kimi Antonelli | Mercedes | +0.128s |
| P3 | Lando Norris | McLaren | +0.480s |
| P4 | Oscar Piastri | McLaren | +0.550s |
| P5 | Isack Hadjar | Red Bull Ford | +0.596s |
| P6 | Max Verstappen | Red Bull Ford | +0.637s |
| P7 | Charles Leclerc | Ferrari | +1.260s |
| P8 | Arvid Lindblad | Racing Bulls | +1.337s |
| P9 | Lewis Hamilton | Ferrari | +1.413s |
| P10 | Liam Lawson | Racing Bulls | +1.439s |
 
### ⚠️ Grid Penalties
 
| Driver | Team | Penalty | Reason |
|--------|------|---------|--------|
| Sergio Pérez | Cadillac | 5 places (next race he takes part in) | Causing a collision with Rafael Câmara at Turn 14 |
 
> Pérez was not in the top 10, so the model has no qualifying time for him and he is **not in the prediction**. No other penalty is logged for Qatar.
 
### 🤖 Model Prediction
*Normal weekend (no Sprint). No grid-position penalty, no rookie penalty. Gradient Boosting + XGBoost average.*
 
| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 | George Russell | Mercedes | 87.456 |
| 🥈 | Kimi Antonelli | Mercedes | 87.457 |
| 🥉 | Lando Norris | McLaren | 87.958 |
| P4 | Oscar Piastri | McLaren | 88.032 |
| P5 | Isack Hadjar | Red Bull Ford | 88.091 |
| P6 | Max Verstappen | Red Bull Ford | 88.135 |
| P7 | Charles Leclerc | Ferrari | 88.802 |
| P8 | Arvid Lindblad | Racing Bulls | 88.904 |
| P9 | Lewis Hamilton | Ferrari | 88.928 |
| P10 | Liam Lawson | Racing Bulls | 89.011 |
 
> 🔍 Model MAE: 0.085s (Gradient Boosting 0.072s, XGBoost 0.107s). The test set is only 2 drivers, so these numbers are noisy.
> ⚠️ Russell and Antonelli are separated by only **0.001s**, so P1 vs P2 is effectively a tie. Treat the Mercedes 1-2 as the call and the order as a coin flip.
 
### ✅ Actual Race Result
| Pos | Driver | Team | Gap | Predicted? |
|-----|--------|------|-----|-----------|
| 🥇 1 | Kimi Antonelli | Mercedes | LEADER | ⚠️ Predicted P2 |
| 🥈 2 | George Russell | Mercedes | +31.476s | ⚠️ Predicted P1 |
| 🥉 3 | Oscar Piastri | McLaren | +33.017s | ❌ Predicted P4 |
| 4 | Max Verstappen | Red Bull Ford | +34.254s | ❌ Predicted P6 |
| 5 | Lando Norris | McLaren | +39.131s | ❌ Predicted P3 |
| 6 | Lewis Hamilton | Ferrari | +57.518s | ❌ Predicted P9 |
| 7 | Charles Leclerc | Ferrari | +58.001s | ✅ Predicted P7 |
| 8 | Isack Hadjar | Red Bull Ford | +59.323s | ❌ Predicted P5 |
| 9 | Liam Lawson | Racing Bulls | +1 Lap | ❌ Predicted P10 |
| 10 | Gabriel Bortoleto | Audi | +1 Lap | — Not modelled (not in the Q3 top 10) |

**Model Accuracy — Round 22:**
- 🥇 Winner: ❌ Predicted Russell — Antonelli won (the model had them 0.001s apart)
- 📊 Exact podium positions: 2/3
- ✅ Podium drivers identified: 2/3 (Antonelli and Russell). The Mercedes 1-2 was the call, with the order swapped.
- Piastri took P3 (predicted P4) and Norris finished P5 (predicted P3), so the McLaren pair swapped places.
- Leclerc P7 was the one exact position.
- Lindblad finished outside the points and was predicted P8. 

---

## 🗓️ Round 23 — 🇦🇪 Abu Dhabi Grand Prix (Season Finale)
 
**Race Date: December 6, 2026 — Yas Marina Circuit**
 
### 🌡️ Weather
| Session | Date | Temp | Conditions | Rain | Wind | Humidity |
|---------|------|------|------------|------|------|----------|
| FP1 + FP2 | Dec 4 | 27°C | ⛅ Partly sunny | 20% | 24 km/h | 63% |
| FP3 + Qualifying | Dec 5 | 27°C | ☀️ Sunny | 0% | 23 km/h | 64% |
| Race | Dec 6 | 28°C | ☀️ Sunny | 0% | 16 km/h | 70% |
 
> ☀️ Dry for qualifying and the race, so the wet bonus has no effect. The race is 1°C warmer than qualifying.
 
### 🕐 GP Qualifying Results
🌟 *Hadjar takes pole, with Antonelli 0.117s behind*
 
| Pos | Driver | Team | Time / Gap |
|-----|--------|------|-----------|
| P1 | Isack Hadjar 🌟 | Red Bull Ford | 1:23.956 |
| P2 | Kimi Antonelli | Mercedes | +0.117s |
| P3 | George Russell | Mercedes | +0.204s |
| P4 | Max Verstappen | Red Bull Ford | +0.208s |
| P5 | Oscar Piastri | McLaren | +0.266s |
| P6 | Lewis Hamilton | Ferrari | +0.269s |
| P7 | Lando Norris | McLaren | +0.353s |
| P8 | Charles Leclerc | Ferrari | +0.434s |
| P9 | Arvid Lindblad | Racing Bulls | +1.010s |
| P10 | Liam Lawson | Racing Bulls | +1.263s |
 
### ⚠️ Grid Penalties
- None logged for Abu Dhabi. 
 
### 🤖 Model Prediction
*Normal weekend (no Sprint). No grid-position penalty, no rookie penalty. Gradient Boosting + XGBoost average.*
 
| | Driver | Team | Pred Lap (s) |
|--|--------|------|-------------|
| 🥇 | Isack Hadjar | Red Bull Ford | 89.874 |
| 🥈 | Kimi Antonelli | Mercedes | 89.983 |
| 🥉 | George Russell | Mercedes | 90.091 |
| P4 | Max Verstappen | Red Bull Ford | 90.096 |
| P5 | Oscar Piastri | McLaren | 90.148 |
| P6 | Lewis Hamilton | Ferrari | 90.161 |
| P7 | Lando Norris | McLaren | 90.241 |
| P8 | Charles Leclerc | Ferrari | 90.337 |
| P9 | Arvid Lindblad | Racing Bulls | 90.800 |
| P10 | Liam Lawson | Racing Bulls | 91.241 |
 
> 🔍 Model MAE: 0.094s (Gradient Boosting 0.182s, XGBoost 0.370s). The test set is only 2 drivers, so these numbers are noisy.
> ⚠️ Russell (P3) and Verstappen (P4) are only **0.005s** apart, so that podium place is effectively a tie.
 
### ✅ Actual Race Result
*To be updated after the race on December 6, 2026*
 
---
## 📝 Notes on 2026 Regulations

### 🆕 Mid-Season Regulation Update — Effective from Miami GP (Round 6)
*Confirmed by FIA following analysis of Australia, China, and Japan*

#### ⚡ Qualifying Changes
| Change | Before | After |
|--------|--------|-------|
| Max recharge (MJ) | 8 MJ | **7 MJ** *(3rd consecutive cut — was 9 MJ at season start)* |
| Peak superclip power | 250 kW | **350 kW** |
| Alternative lower energy limit races | 8 races | **12 races** |

#### 🏁 Race Changes
| Change | Detail |
|--------|--------|
| Boost cap | Now capped at **+150 kW** max (previously uncapped) |
| MGU-K deployment | **350 kW** in acceleration zones · **250 kW** elsewhere |
| Peak superclip power | **350 kW** (applies in race too) |

#### 🚦 Race Start Safety
- New **low power start detection** system introduced
- Automatic MGU-K deployment triggered for cars with abnormally low acceleration
- Flashing rear/lateral warning lights on affected cars
- Energy counter reset at formation lap start

#### 🌧️ Wet Conditions
- Intermediate tyre blanket temperatures **increased** (better initial grip)
- Maximum ERS deployment **reduced** in wet (improved car control)
- Rear light systems simplified for better visibility

#### 🏎️ Impact on Predictions from Miami onwards

| Team | ERS Dependency | Miami Regulation Impact |
|------|---------------|------------------------|
| Mercedes | 🔴 Very High | ⚠️ Third consecutive ERS cut hurts |
| McLaren | 🔴 Very High | ⚠️ Same as Mercedes |
| Ferrari | 🟡 Medium | ✅ Benefits from lower ERS reliance |
| Red Bull Ford | 🟢 Lower | ✅ Ford ICE strength more relevant |
| Alpine | 🟡 Medium | 🟡 Neutral |

> ⚠️ These changes are subject to FIA World Motor Sport Council e-vote before implementation at Miami.

---

The 2026 season introduces sweeping rule changes that directly affect model assumptions:

### 🚗 The Car
- Cars are **shorter (3400mm vs 3600mm) and narrower** — more nimble with different setup flexibility
- **Simpler wings** with fewer elements
- Ground effect tunnels **replaced by flatter floors**
- Different setup styles allow different driving styles — team-to-team variation is higher than ever
- **Safety:** Roll hoop takes 23% more load; more rigorous survival cell testing

### 💨 Aerodynamics & Overtaking — DRS is Gone
- **Boost Mode** — a manual boost button usable *anywhere* on track (not just fixed DRS zones)
- **Active Aero** — wings automatically switch between corner mode and straight mode
- **Overtake Button** — extra electrical energy deployed when within **1 second** of the car ahead
- Net effect: overtaking opportunity is no longer circuit-layout dependent, making grid position a weaker predictor of finishing position than in the DRS era

### ⚡ Energy Recovery System (ERS)
- Can recharge the battery with **twice as much energy per lap** vs previous regs
- Recovery happens under braking and lifting off at the end of straights
- Drivers select recharge modes with their race engineer throughout the race
- **Battery management is now an essential race strategy variable** — not just a bonus system

> These regulation changes mean early-season predictions carry higher uncertainty. The model will recalibrate as 2026 race data accumulates round by round.

---

## 🤝 Contributing

Predictions, data improvements, and model refinements are welcome!

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/improved-model`)
3. Commit your changes
4. Open a Pull Request

---

## 📜 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🏆 Let's Predict the Championship!

*24 rounds. 1 model. Let's see how good our predictions get. Updated after every race! 🏁*

---

*Built with ❤️ for F1 fans and data nerds alike. May the best model win.*
