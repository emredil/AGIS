# AGIS – Adaptive Grid Intelligence System

AGIS (Adaptive Grid Intelligence System) is a **physics-informed, hybrid simulation and visualization platform** for designing, simulating, and analyzing **renewable-integrated microgrids**.
It combines **stochastic physical models**, **machine-learning–assisted prediction**, **network optimization**, and an **interactive graphical user interface**.

AGIS is designed as a **digital twin–style system** for research, education, and early-stage engineering analysis of microgrids.

---

##  Key Features

*  **Interactive Microgrid Designer (GUI)**

  * Drag-and-drop placement of components
  * Visual network construction
  * Real-time parameter editing
*  **Wind Turbine Modeling**

  * Stochastic wind dynamics
  * Physical power curve + ML correction
*  **Solar PV & Solar Thermal Modeling**

  * Irradiance uncertainty
  * Temperature-dependent efficiency
  * Thermal inertia effects
*  **Electrical Network Modeling**

  * Graph-based grid topology
  * Distance & resistance matrices
  * Voltage optimization
*  **Transformer Thermal & Risk Analysis**

  * Heat transfer modeling
  * Failure probability estimation
  * Uncertainty-aware risk metrics
*  **Web-Based Simulation Dashboard**

  * Time-series plots
  * Voltage profiles
  * Risk and uncertainty visualization

---

##  Conceptual Architecture

AGIS follows a **hybrid physics–ML architecture**:

```
Physical Models  →  ML Residual Models  →  Optimization  →  Risk & Uncertainty
        ↓                     ↓
   Interpretability      Adaptability
```

* **Physics models** ensure realism and stability
* **Machine learning** corrects unmodeled dynamics
* **Optimization** balances network performance
* **Uncertainty estimation** enables risk-aware decisions

AGIS intentionally avoids black-box, end-to-end ML in favor of **interpretable, safety-oriented modeling**.

---

## 📂 Project Structure

```
AGIS/
│
├── AGIS.py            # Core simulation engine (physics + ML + optimization)
├── AGIS_UI.py         # PyQt5-based microgrid designer GUI
├── config.json        # Auto-generated simulation configuration
├── README.md          # Project documentation
└── requirements.txt   # Python dependencies (recommended)
```

---

## 🖥 AGIS_UI – Microgrid Designer

The **AGIS Microgrid Designer** allows users to visually construct a microgrid before simulation.

### Supported Components

* Wind Turbine
* Solar PV Panel
* Solar Thermal Collector
* Transformer
* Electrical Node
* Transmission Line

### GUI Capabilities

* Zoom & pan canvas
* Snap-to-grid placement
* Editable component parameters
* Automatic network matrix generation
* Manual editing of:

  * Adjacency matrix
  * Distance matrix
  * Resistance matrix

The GUI exports a complete `config.json` file that is passed directly to the AGIS simulation engine.

---

##  Running the Project

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/AGIS.git
cd AGIS
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

Minimum required packages:

* `numpy`
* `scipy`
* `torch`
* `pyqt5`
* `dash`
* `plotly`
* `psutil`

---

### 3. Launch the GUI

```bash
python AGIS_UI.py
```

---

### 4. Design & Run a Simulation

1. Add components using the toolbar
2. Connect nodes with lines
3. Edit parameters in the Properties panel
4. Click **Run Simulation**
5. A browser window opens automatically at:

```
http://127.0.0.1:8050/
```

---

##  Simulation Outputs

AGIS produces:

* Time-series power output (wind, PV, thermal)
* Optimized node voltages
* Transformer temperature evolution
* Failure risk probability with uncertainty bounds
* Line voltage distributions
* System-level power balance indicators

These outputs are visualized in an interactive dashboard.

---

## ⚙ Configuration System

All simulations are driven by a generated `config.json` file containing:

* Component counts
* Physical parameters
* Network topology
* Electrical properties

This allows:

* Headless execution
* Batch simulations
* Easy reproducibility

---

##  Intended Use Cases

* Microgrid concept design
* Renewable integration studies
* Digital twin prototyping
* Power systems education
* Research on physics-ML hybrid modeling

>  **Not intended for real-time operational control or safety-critical deployment**

---

##  Limitations & Disclaimer

* Models are simplified and research-oriented
* ML components are illustrative, not fully trained
* Results should not be used for certification or industrial operation
* No frequency or protection modeling is included

---

##  Future Extensions

* Energy storage & batteries
* Frequency and inertia modeling
* True physics-informed neural networks (PINNs)
* Online learning / adaptive digital twin
* Multi-microgrid coordination
* Export to power-flow tools (MATPOWER, OpenDSS)

---

##  License

This project is released under the **MIT License**.
See the `LICENSE` file for details.

---

##  Contributions

Contributions, issues, and feature requests are welcome.
Please open an issue or submit a pull request.

---

## 📧 Contact

For research collaboration or questions:

**Author:** *Emre Dil*

**Email:** *[[emredil@sakarya.edu.tr](mailto:emredil@sakarya.edu.tr)]*

Computational Physicist | Scientific Modeling | Simulation & Stability

16+ years in theoretical and applied physics, power systems, and data-driven modeling.


---

> **AGIS aims to bridge physical realism and intelligent adaptability in next-generation microgrid modeling.**

