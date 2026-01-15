import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Suppress oneDNN warnings

import numpy as np
import torch
import torch.nn as nn
from scipy.linalg import expm
from scipy.sparse import diags
from dash import Dash, dcc, html, Input, Output
import plotly.graph_objs as go
import random
import time
import webbrowser
import sys
import json
import socket
import psutil
import sdeint

def simulate_wind_speed(t_span, dt, v_mean, gamma, sigma, n_turbines):
    """Simulate multivariate Ornstein-Uhlenbeck wind speed for n_turbines."""
    def f(v, t):
        return -gamma * (v - v_mean)
    def g(v, t):
        return sigma * np.ones((n_turbines, 1))
    t = np.arange(0, t_span, dt)
    v0 = v_mean * np.ones(n_turbines)
    v = sdeint.itoint(f, g, v0, t)
    print(f"Simulated wind speeds shape: {v.shape}")
    return t, v

def power_curve(v, P_rated, v_cut_in, v_rated, v_cut_out):
    """Turbine power curve."""
    if v < v_cut_in or v > v_cut_out:
        return 0.0
    elif v < v_rated:
        return P_rated * ((v - v_cut_in) / (v_rated - v_cut_in))**3
    else:
        return P_rated

def simulate_current(t_span, dt, I_mean, sigma_I):
    """Simulate transformer current with Gaussian noise."""
    t = np.arange(0, t_span, dt)
    I = I_mean + sigma_I * np.random.randn(len(t))
    return t, np.clip(I, 0, None)

def simulate_irradiance(t_span, dt, G_mean, sigma_G):
    """Simulate solar irradiance with Gaussian noise."""
    t = np.arange(0, t_span, dt)
    G = G_mean + sigma_G * np.random.randn(len(t))
    return t, np.clip(G, 50, 1000)

def simulate_city_power(t_span, dt, P_mean, sigma_P):
    """Simulate city grid power with Gaussian noise."""
    t = np.arange(0, t_span, dt)
    P = P_mean + sigma_P * np.random.randn(len(t))
    return t, np.clip(P, 0, None)

def get_user_inputs():
    """Get microgrid parameters from config file or user input."""
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'r') as f:
            config = json.load(f)
        n = config['n_turbines']
        turbine_params = config['turbines']
        p = config['n_solar_pv']
        solar_pv_params = config['solar_pv']
        c = config['n_city_grids']
        city_grid_params = config['city_grids']
        k = config['k_nodes']
        network_params = {
            'grid_adj': np.array(config['network']['grid_adj']),
            'grid_dist': np.array(config['network']['grid_dist']),
            'R_network': np.array(config['network']['R_network'])
        }
        m = config['m_transformers']
        transformer_params = config['transformers']
        i = config['i_lines']
        line_params = config['lines']
        r = config['r_inverters']
        inverter_params = config['inverters']
        l = config['l_loads']
        load_params = config['loads']
        print(f"Config loaded: {n} turbines, {p} solar PV, {c} city grids, {k} nodes, {m} transformers, {i} lines, {r} inverters, {l} loads")
        return n, turbine_params, p, solar_pv_params, c, city_grid_params, k, network_params, m, transformer_params, i, line_params, r, inverter_params, l, load_params
    else:
        print("Welcome to AGIS - Enter your microgrid parameters:")
        n = int(input("Enter number of wind turbines (e.g., 2): "))
        turbine_params = []
        for j in range(n):
            v_mean = float(input(f"Turbine {j+1} - Mean wind speed (m/s, e.g., 8): "))
            gamma = float(input(f"Turbine {j+1} - Reversion rate (1/s, e.g., 0.1): "))
            sigma = float(input(f"Turbine {j+1} - Volatility (m/s, e.g., 1): "))
            P_rated = float(input(f"Turbine {j+1} - Rated power (kW, e.g., 2000): "))
            v_cut_in = float(input(f"Turbine {j+1} - Cut-in speed (m/s, e.g., 3): "))
            v_rated = float(input(f"Turbine {j+1} - Rated speed (m/s, e.g., 12): "))
            v_cut_out = float(input(f"Turbine {j+1} - Cut-out speed (m/s, e.g., 25): "))
            turbine_params.append({
                'v_mean': v_mean, 'gamma': gamma, 'sigma': sigma,
                'P_rated': P_rated, 'v_cut_in': v_cut_in, 'v_rated': v_rated, 'v_cut_out': v_cut_out
            })

        p = int(input("Enter number of solar PV panels (e.g., 2): "))
        solar_pv_params = []
        for j in range(p):
            G_mean = float(input(f"Solar PV {j+1} - Mean irradiance (W/m^2, e.g., 600): "))
            sigma_G = float(input(f"Solar PV {j+1} - Irradiance volatility (W/m^2, e.g., 100): "))
            A = float(input(f"Solar PV {j+1} - Panel area (m^2, e.g., 2): "))
            eta = float(input(f"Solar PV {j+1} - Efficiency (e.g., 0.2): "))
            beta = float(input(f"Solar PV {j+1} - Temperature coefficient (1/K, e.g., 0.004): "))
            T_ambient = float(input(f"Solar PV {j+1} - Ambient temperature (K, e.g., 298): "))
            solar_pv_params.append({
                'G_mean': G_mean, 'sigma_G': sigma_G, 'A': A, 'eta': eta, 'beta': beta, 'T_ambient': T_ambient
            })

        c = int(input("Enter number of city grid connections (e.g., 1): "))
        city_grid_params = []
        for j in range(c):
            P_mean = float(input(f"City Grid {j+1} - Mean power (kW, e.g., 10000): "))
            sigma_P = float(input(f"City Grid {j+1} - Power volatility (kW, e.g., 500): "))
            city_grid_params.append({
                'P_mean': P_mean, 'sigma_P': sigma_P
            })

        k = int(input("Enter number of microgrid nodes (e.g., 4): "))
        print(f"Enter {k}x{k} adjacency matrix (0/1, row-by-row, space-separated):")
        grid_adj = np.array([[int(x) for x in input(f"Row {i+1}: ").split()] for i in range(k)])
        print(f"Enter {k}x{k} distance matrix (meters, row-by-row, space-separated):")
        grid_dist = np.array([[float(x) for x in input(f"Row {i+1}: ").split()] for i in range(k)])
        print(f"Enter {k}x{k} resistance matrix (ohms, row-by-row, space-separated):")
        R_network = np.array([[float(x) for x in input(f"Row {i+1}: ").split()] for i in range(k)])
        network_params = {'grid_adj': grid_adj, 'grid_dist': grid_dist, 'R_network': R_network}

        m = int(input("Enter number of transformers (e.g., 2): "))
        transformer_params = []
        for j in range(m):
            I_mean = float(input(f"Transformer {j+1} - Mean current (A, e.g., 10): "))
            sigma_I = float(input(f"Transformer {j+1} - Current volatility (A, e.g., 2): "))
            T_inf = float(input(f"Transformer {j+1} - Ambient temperature (K, e.g., 298): "))
            R_thermal = float(input(f"Transformer {j+1} - Thermal resistance (ohm, e.g., 0.1): "))
            k = float(input(f"Transformer {j+1} - Thermal conductivity (W/m.K, e.g., 50): "))
            rho = float(input(f"Transformer {j+1} - Density (kg/m^3, e.g., 7800): "))
            cp = float(input(f"Transformer {j+1} - Specific heat (J/kg.K, e.g., 500): "))
            h = float(input(f"Transformer {j+1} - Convection coefficient (W/m^2.K, e.g., 10): "))
            transformer_params.append({
                'I_mean': I_mean, 'sigma_I': sigma_I, 'T_inf': T_inf,
                'R_thermal': R_thermal, 'k': k, 'rho': rho, 'cp': cp, 'h': h
            })

        i = int(input("Enter number of transmission lines (e.g., 2): "))
        line_params = []
        for j in range(i):
            L = float(input(f"Line {j+1} - Length (m, e.g., 1000): "))
            R_electro = float(input(f"Line {j+1} - Resistance (ohm/m, e.g., 0.01): "))
            L_ind = float(input(f"Line {j+1} - Inductance (H/m, e.g., 0.001): "))
            C = float(input(f"Line {j+1} - Capacitance (F/m, e.g., 0.000001): "))
            N_x = int(input(f"Line {j+1} - Spatial points (e.g., 10): "))
            line_params.append({'L': L, 'R_electro': R_electro, 'L_ind': L_ind, 'C': C, 'N_x': N_x})

        r = int(input("Enter number of inverters (e.g., 2): "))
        inverter_params = []
        for j in range(r):
            eta_inv = float(input(f"Inverter {j+1} - Efficiency (e.g., 0.95): "))
            P_max = float(input(f"Inverter {j+1} - Max power (kW, e.g., 5000): "))
            inverter_params.append({'eta_inv': eta_inv, 'P_max': P_max})

        l = int(input("Enter number of loads (e.g., 3): "))
        load_params = []
        for j in range(l):
            P_demand = float(input(f"Load {j+1} - Demand power (kW, e.g., 2000): "))
            sigma_d = float(input(f"Load {j+1} - Demand volatility (kW, e.g., 200): "))
            load_params.append({'P_demand': P_demand, 'sigma_d': sigma_d})

        return n, turbine_params, p, solar_pv_params, c, city_grid_params, k, network_params, m, transformer_params, i, line_params, r, inverter_params, l, load_params

class SolarPVModel:
    def __init__(self, G_mean, sigma_G, A, eta, beta, T_ambient):
        self.G_mean = G_mean
        self.sigma_G = sigma_G
        self.A = A
        self.eta = eta
        self.beta = beta
        self.T_ambient = T_ambient
        self.T_ref = 298.0
        self.alpha_abs = 0.9
        self.h_conv = 15.0
        self.model = self._build_lstm()
        self.last_G = G_mean
        self.last_P = 0.0

    def _build_lstm(self):
        class LSTMModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(input_size=2, hidden_size=64, num_layers=1, batch_first=True)
                self.fc = nn.Linear(64, 1)
            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :])
        return LSTMModel()

    def train(self, G_data, T_ambient_data, P_data):
        print("Training SolarPVModel...")
        start_time = time.time()
        X = torch.tensor(np.vstack((G_data[:-1], T_ambient_data[:-1])).T, dtype=torch.float32).reshape(-1, 1, 2)
        y = torch.tensor(P_data[1:], dtype=torch.float32).reshape(-1, 1)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        for epoch in range(50):
            self.model.train()
            optimizer.zero_grad()
            out = self.model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
        print(f"SolarPVModel trained in {time.time() - start_time:.2f} seconds")

    def predict(self, t, dt=0.1):
        t, G_t = simulate_irradiance(t, dt, self.G_mean, self.sigma_G)
        self.last_G = G_t[0]
        T_cell = self.T_ambient + (self.last_G * self.alpha_abs / self.h_conv)
        P_phys = self.last_G * self.A * self.eta * (1 - self.beta * (T_cell - self.T_ref))
        P_phys = np.clip(P_phys, 0, 1000 * self.A * self.eta)
        X = torch.tensor([[self.last_G, self.T_ambient]], dtype=torch.float32).reshape(1, 1, 2)
        self.model.eval()
        with torch.no_grad():
            P_ml = self.model(X).item()
        P_new = 0.5 * (P_phys + P_ml)
        self.last_P = P_new
        print(f"Solar PV predicted power: {P_new:.2f} W, irradiance: {self.last_G:.2f} W/m^2")
        return P_new, self.last_G

class CityGridModel:
    def __init__(self, P_mean, sigma_P):
        self.P_mean = P_mean
        self.sigma_P = sigma_P
        self.last_P = P_mean

    def predict(self, t, dt=0.1):
        t, P_t = simulate_city_power(t, dt, self.P_mean, self.sigma_P)
        self.last_P = P_t[0]
        print(f"City Grid predicted power: {self.last_P:.2f} kW")
        return self.last_P

class StochasticModel:
    def __init__(self, v_mean, gamma, sigma, P_rated, v_cut_in, v_rated, v_cut_out):
        self.v_mean = v_mean
        self.gamma = gamma
        self.sigma = sigma
        self.P_rated = P_rated
        self.v_cut_in = v_cut_in
        self.v_rated = v_rated
        self.v_cut_out = v_cut_out
        self.model = self._build_lstm()
        self.last_v = v_mean
        self.last_P = 0.0

    def _build_lstm(self):
        class LSTMModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(input_size=1, hidden_size=64, num_layers=1, batch_first=True)
                self.fc = nn.Linear(64, 1)
            def forward(self, x):
                out, _ = self.lstm(x)
                return self.fc(out[:, -1, :])
        return LSTMModel()

    def train(self, v_data, P_data):
        print("Training StochasticModel...")
        start_time = time.time()
        X = torch.tensor(v_data[:-1], dtype=torch.float32).reshape(-1, 1, 1)
        y = torch.tensor(P_data[1:], dtype=torch.float32).reshape(-1, 1)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        for epoch in range(50):
            self.model.train()
            optimizer.zero_grad()
            out = self.model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
        print(f"StochasticModel trained in {time.time() - start_time:.2f} seconds")

    def predict(self, t, dt=0.1):
        def f(v, t): return -self.gamma * (v - self.v_mean)
        def g(v, t): return self.sigma * np.ones((1, 1))
        v_new = sdeint.itoint(f, g, np.array([self.last_v]), np.array([0, dt]))[-1, 0]
        self.last_v = v_new
        P_phys = power_curve(v_new, self.P_rated, self.v_cut_in, self.v_rated, self.v_cut_out)
        X = torch.tensor([[self.last_v]], dtype=torch.float32).reshape(1, 1, 1)
        self.model.eval()
        with torch.no_grad():
            P_ml = self.model(X).item()
        P_new = 0.5 * (P_phys + P_ml)
        self.last_P = P_new
        print(f"Turbine predicted power: {P_new:.2f} kW, wind speed: {v_new:.2f} m/s")
        return P_new, v_new

class InverterModel:
    def __init__(self, eta_inv, P_max):
        self.eta_inv = eta_inv
        self.P_max = P_max

    def convert(self, P_in):
        P_out = min(P_in * self.eta_inv, self.P_max)
        print(f"Inverter output power: {P_out:.2f} kW from input {P_in:.2f} kW")
        return P_out

class ThermalPredictor:
    def __init__(self, I_mean, sigma_I, T_inf, R_thermal, k, rho, cp, h):
        self.I_mean = I_mean
        self.sigma_I = sigma_I
        self.T_inf = T_inf
        self.R_thermal = R_thermal
        self.k = k
        self.rho = rho
        self.cp = cp
        self.h = h
        self.model = self._build_cnn()
        self.last_T = T_inf
        self.last_I = I_mean
        self.r_max = 0.1
        self.N_r = 10

    def _build_cnn(self):
        class CNNModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv1d(2, 16, kernel_size=3, padding=1)
                self.fc = nn.Linear(16 * 10, 1)
            def forward(self, x):
                x = x.permute(0, 2, 1)
                x = torch.relu(self.conv(x))
                x = x.view(x.size(0), -1)
                return self.fc(x)
        return CNNModel()

    def train(self, I_data, T_data):
        print("Training ThermalPredictor...")
        start_time = time.time()
        seq_len = 10
        n_samples = len(I_data[:-1]) // seq_len * seq_len
        X = np.stack((I_data[:-1][:n_samples], T_data[:-1][:n_samples]), axis=-1)
        X = torch.tensor(X, dtype=torch.float32).reshape(-1, seq_len, 2)
        y = torch.tensor(T_data[1:][:n_samples], dtype=torch.float32).reshape(-1, 1)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        for epoch in range(50):
            self.model.train()
            optimizer.zero_grad()
            out = self.model(X)
            loss = criterion(out, y[::seq_len])
            loss.backward()
            optimizer.step()
        print(f"ThermalPredictor trained in {time.time() - start_time:.2f} seconds")

    def predict(self, t, dt=0.1, I_input=None):
        if I_input is not None:
            self.last_I = I_input
        else:
            _, I_t = simulate_current(dt, dt, self.I_mean, self.sigma_I)
            self.last_I = I_t[0]
        dr = self.r_max / self.N_r
        T = np.ones(self.N_r) * self.last_T
        Q_t = self.R_thermal * self.last_I**2
        for _ in range(int(t / dt)):
            d2T_dr2 = np.concatenate(([0], (T[2:] - 2 * T[1:-1] + T[:-2]) / dr**2, [0]))
            dT_dr = (T[1:] - T[:-1]) / dr
            r = np.linspace(dr, self.r_max, self.N_r)
            dT_dt = (self.k / (self.rho * self.cp)) * (d2T_dr2[1:-1] + (dT_dr[:-1] / r[1:-1])) + \
                    (Q_t - self.h * (np.mean(T) - self.T_inf)) / (self.rho * self.cp)
            T[1:-1] += dT_dt * dt
            T[-1] = T[-2] + dr * self.h * (self.T_inf - T[-1]) / self.k
        T_mean = np.mean(T)
        X = torch.tensor([[self.last_I, T_mean]], dtype=torch.float32).reshape(1, 1, 2).repeat(1, 10, 1)
        self.model.eval()
        with torch.no_grad():
            T_ml = self.model(X).item()
        T_new = 0.5 * (T_mean + T_ml)
        R_t = 1 / (1 + np.exp(-(0.1 * self.last_I**2 + 0.01 * T_new - 5)))
        self.last_T = T_new
        print(f"Transformer predicted temp: {T_new:.2f} K, current: {self.last_I:.2f} A, risk: {R_t:.2f}")
        return T_new, self.last_I, R_t

class UncertaintyHandler:
    def __init__(self):
        self.model = self._build_bnn()

    def _build_bnn(self):
        class BNNModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(2, 32)
                self.fc2 = nn.Linear(32, 1)
            def forward(self, x):
                x = torch.relu(self.fc1(x))
                return torch.sigmoid(self.fc2(x))
        return BNNModel()

    def train(self, I_data, T_data, R_data):
        print("Training UncertaintyHandler...")
        start_time = time.time()
        X = torch.tensor(np.vstack((I_data, T_data)).T, dtype=torch.float32)
        y = torch.tensor(R_data, dtype=torch.float32).reshape(-1, 1)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.BCELoss()
        for epoch in range(50):
            self.model.train()
            optimizer.zero_grad()
            out = self.model(X)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
        print(f"UncertaintyHandler trained in {time.time() - start_time:.2f} seconds")

    def update(self, I_t, T_t):
        X = torch.tensor([[I_t, T_t]], dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            R_pred = self.model(X).item()
        R_std = 0.1 * R_pred * (1 - R_pred)
        print(f"Transformer failure risk: {R_pred:.2f} +- {R_std:.2f}")
        return R_pred, R_std

class LoadModel:
    def __init__(self, P_demand, sigma_d):
        self.P_demand = P_demand
        self.sigma_d = sigma_d
        self.last_P = P_demand

    def demand(self, t, dt=0.1):
        t, P_t = simulate_city_power(t, dt, self.P_demand, self.sigma_d)  # Reuse simulate_city_power for loads
        self.last_P = P_t[0]
        print(f"Load demand: {self.last_P:.2f} kW")
        return self.last_P

class NetworkOptimizer:
    def __init__(self, adj_matrix, dist_matrix, R):
        self.adj = adj_matrix
        self.R = R
        self.P_target = None

    def loss(self, V):
        V_diff = V[:, None] - V[None, :]
        loss = np.sum(self.R * self.adj * V_diff**2)
        penalty = np.sum((np.sum(self.adj * V_diff, axis=1) - self.P_target)**2)
        return loss + 100 * penalty

    def optimize(self, P_target, V0):
        self.P_target = P_target
        from scipy.optimize import minimize
        result = minimize(self.loss, V0, method='BFGS')
        print(f"Network optimization result: {result.x}")
        return result.x

class ElectroOptimizer:
    def __init__(self, L, R_electro, L_ind, C, N_x):
        self.L = L
        self.R_electro = R_electro
        self.L_ind = L_ind
        self.C = C
        self.N_x = N_x
        self.dx = L / N_x

    def get_real_time_data(self):
        V_source = random.uniform(220000, 240000)
        I_t = random.uniform(50, 70)
        P_demand = random.uniform(10e6, 15e6)
        print(f"Line real-time data: V_source={V_source:.2f} V, I_t={I_t:.2f} A, P_demand={P_demand:.2f} W")
        return V_source, I_t, P_demand

    def optimize(self, t, dt=0.01):
        V_source, I_t, P_demand = self.get_real_time_data()
        V = np.linspace(V_source, V_source * 0.9, self.N_x)
        I = np.ones(self.N_x) * I_t
        for _ in range(int(t / dt)):
            dV_dx = (V[1:] - V[:-1]) / self.dx
            dI_dt = -(self.R_electro * I[:-1] + dV_dx) / self.L_ind
            I[:-1] += dI_dt * dt
            dI_dx = (I[1:] - I[:-1]) / self.dx
            dV_dt = -dI_dx / self.C
            V[1:-1] += dV_dt[1:] * dt
            total_power = np.sum(V * I * self.dx)
            if total_power != 0:
                V = V * (P_demand / total_power)
        P_loss = np.sum(self.R_electro * I**2 * self.dx)
        print(f"Line optimization: V={V[:5]}..., P_loss={P_loss:.2f} W, I_t={I_t:.2f} A")
        return np.real(V), P_loss, I_t

class Microgrid:
    def __init__(self, n, turbine_params, p, solar_pv_params, c, city_grid_params, k, network_params, m, transformer_params, i, line_params, r, inverter_params, l, load_params):
        self.turbines = [StochasticModel(**params) for params in turbine_params]
        self.solar_pvs = [SolarPVModel(**params) for params in solar_pv_params]
        self.city_grids = [CityGridModel(**params) for params in city_grid_params]
        self.network = NetworkOptimizer(
            adj_matrix=network_params['grid_adj'],
            dist_matrix=network_params['grid_dist'],
            R=network_params['R_network']
        )
        self.transformers = [ThermalPredictor(**params) for params in transformer_params]
        self.lines = [ElectroOptimizer(**params) for params in line_params]
        self.inverters = [InverterModel(**params) for params in inverter_params]
        self.loads = [LoadModel(**params) for params in load_params]
        self.uncertainty_handlers = [UncertaintyHandler() for _ in range(m)]
        self.n, self.p, self.c, self.k, self.m, self.i, self.r, self.l = n, p, c, k, m, i, r, l

    def train(self):
        print("Training models...")
        t_span, dt = 100, 0.1
        for idx, turbine in enumerate(self.turbines):
            t, v_data = simulate_wind_speed(t_span, dt, turbine.v_mean, turbine.gamma, turbine.sigma, 1)
            P_data = np.array([power_curve(v, turbine.P_rated, turbine.v_cut_in, turbine.v_rated, turbine.v_cut_out) for v in v_data[0]])
            turbine.train(v_data[0], P_data)
            print(f"Turbine {idx+1} trained")
        for idx, pv in enumerate(self.solar_pvs):
            t, G_data = simulate_irradiance(t_span, dt, pv.G_mean, pv.sigma_G)
            T_ambient_data = np.ones_like(G_data) * pv.T_ambient
            T_cell_data = T_ambient_data + (G_data * pv.alpha_abs / pv.h_conv)
            P_data = G_data * pv.A * pv.eta * (1 - pv.beta * (T_cell_data - pv.T_ref))
            pv.train(G_data, T_ambient_data, P_data)
            print(f"Solar PV {idx+1} trained")
        for idx, transformer in enumerate(self.transformers):
            t, I_data = simulate_current(t_span, dt, transformer.I_mean, transformer.sigma_I)
            T_data = np.ones_like(I_data) * transformer.T_inf
            R_data = 1 / (1 + np.exp(-(0.1 * I_data**2 + 0.01 * T_data - 5)))
            transformer.train(I_data, T_data)
            self.uncertainty_handlers[idx].train(I_data, T_data, R_data)
            print(f"Transformer {idx+1} and Uncertainty Handler trained")

def free_port(port=8050):
    """Free port 8050 by terminating processes using it."""
    for proc in psutil.process_iter(['pid', 'name']):
        try:
            for conn in proc.connections():
                if conn.laddr.port == port:
                    print(f"Terminating process {proc.pid} using port {port}")
                    proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

def create_dashboard(microgrid):
    """Create Dash dashboard for real-time microgrid visualization."""
    global wind_history, pv_history, city_power_history, risk_history, wind_speeds, pv_irradiances, transformer_temp_history, load_history, total_gen_history
    app = Dash(__name__)

    wind_history = [[] for _ in range(microgrid.n)]
    wind_speeds = [[] for _ in range(microgrid.n)]
    pv_history = [[] for _ in range(microgrid.p)]
    pv_irradiances = [[] for _ in range(microgrid.p)]
    city_power_history = [[] for _ in range(microgrid.c)]
    total_gen_history = []
    transformer_temp_history = [[] for _ in range(microgrid.m)]
    risk_history = [[] for _ in range(microgrid.m)]
    load_history = [[] for _ in range(microgrid.l)]

    app.layout = html.Div([
        html.H1("AGIS Microgrid Dashboard", style={'textAlign': 'center'}),
        html.Div([
            dcc.Graph(id=f'wind-plot-{j}', style={'flex': '1', 'min-width': '400px', 'max-width': '45%'})
            for j in range(microgrid.n)
        ], style={'display': 'flex', 'flex-wrap': 'wrap', 'justify-content': 'center'}),
        html.Div([
            dcc.Graph(id=f'pv-plot-{j}', style={'flex': '1', 'min-width': '400px', 'max-width': '45%'})
            for j in range(microgrid.p)
        ], style={'display': 'flex', 'flex-wrap': 'wrap', 'justify-content': 'center'}),
        html.Div([
            dcc.Graph(id=f'city-plot-{j}', style={'flex': '1', 'min-width': '400px', 'max-width': '45%'})
            for j in range(microgrid.c)
        ], style={'display': 'flex', 'flex-wrap': 'wrap', 'justify-content': 'center'}),
        html.Div([
            dcc.Graph(id='total-power-plot', style={'width': '90%', 'margin': 'auto'})],
              style={'display': 'flex', 'flex-wrap': 'wrap', 'justify-content': 'center'}),
        html.Div([
            dcc.Graph(id=f'load-plot-{j}', style={'flex': '1', 'min-width': '400px', 'max-width': '45%'})
            for j in range(microgrid.l)
        ], style={'display': 'flex', 'flex-wrap': 'wrap', 'justify-content': 'center'}),
        dcc.Graph(id='voltage-plot', style={'width': '90%', 'margin': 'auto'}),
        html.Div([
            dcc.Graph(id=f'transformer-plot-{j}', style={'flex': '1', 'min-width': '400px', 'max-width': '45%'})
            for j in range(microgrid.m)
        ], style={'display': 'flex', 'flex-wrap': 'wrap', 'justify-content': 'center'}),
        html.Div([
            dcc.Graph(id=f'electro-plot-{j}', style={'flex': '1', 'min-width': '400px', 'max-width': '45%'})
            for j in range(microgrid.i)
        ], style={'display': 'flex', 'flex-wrap': 'wrap', 'justify-content': 'center'}),
        html.Div([
            dcc.Graph(id=f'risk-plot-{j}', style={'flex': '1', 'min-width': '400px', 'max-width': '45%'})
            for j in range(microgrid.m)
        ], style={'display': 'flex', 'flex-wrap': 'wrap', 'justify-content': 'center'}),
        dcc.Interval(id='interval', interval=2000, n_intervals=0)
    ])

    @app.callback(
        [Output(f'wind-plot-{j}', 'figure') for j in range(microgrid.n)] +
        [Output(f'pv-plot-{j}', 'figure') for j in range(microgrid.p)] +
        [Output(f'city-plot-{j}', 'figure') for j in range(microgrid.c)] +
        [Output('total-power-plot', 'figure')] +
        [Output(f'load-plot-{j}', 'figure') for j in range(microgrid.l)] +
        [Output('voltage-plot', 'figure')] +
        [Output(f'transformer-plot-{j}', 'figure') for j in range(microgrid.m)] +
        [Output(f'electro-plot-{j}', 'figure') for j in range(microgrid.i)] +
        [Output(f'risk-plot-{j}', 'figure') for j in range(microgrid.m)],
        [Input('interval', 'n_intervals')]
    )
    def update_dashboard(n_intervals):
        global wind_history, pv_history, city_power_history, risk_history, wind_speeds, pv_irradiances, transformer_temp_history, load_history, total_gen_history
        print(f"Updating dashboard (interval {n_intervals})...")
        start_time = time.time()

        if n_intervals == 0:
            for j in range(microgrid.n):
                wind_history[j] = [microgrid.turbines[j].last_P]
                wind_speeds[j] = [microgrid.turbines[j].last_v]
                print(f"Initialized turbine {j+1}: power={wind_history[j][-1]:.2f} kW, speed={wind_speeds[j][-1]:.2f} m/s")
            for j in range(microgrid.p):
                pv_history[j] = [microgrid.solar_pvs[j].last_P]
                pv_irradiances[j] = [microgrid.solar_pvs[j].last_G]
                print(f"Initialized solar PV {j+1}: power={pv_history[j][-1]:.2f} W, irradiance={pv_irradiances[j][-1]:.2f} W/m^2")
            for j in range(microgrid.c):
                city_power_history[j] = [microgrid.city_grids[j].last_P]
                print(f"Initialized city grid {j+1}: power={city_power_history[j][-1]:.2f} kW")
            total_gen_history = [0.0]
            for j in range(microgrid.l):
                load_history[j] = [microgrid.loads[j].last_P]
                print(f"Initialized load {j+1}: demand={load_history[j][-1]:.2f} kW")
            for j in range(microgrid.m):
                transformer_temp_history[j] = [microgrid.transformers[j].T_inf]
                risk_history[j] = [0.0]
                print(f"Initialized transformer {j+1}: temp={transformer_temp_history[j][-1]:.2f} K, risk={risk_history[j][-1]:.2f}")

        turbine_data = []
        for j in range(microgrid.n):
            try:
                P_t, v_t = microgrid.turbines[j].predict(1.0)
                wind_history[j].append(P_t)
                wind_speeds[j].append(v_t)
                print(f"Turbine {j+1} update: power={P_t:.2f} kW, speed={v_t:.2f} m/s")
                turbine_data.append((P_t, v_t))
            except Exception as e:
                print(f"Turbine {j+1} prediction error: {str(e)}")
                turbine_data.append((0.0, 0.0))

        pv_data = []
        for j in range(microgrid.p):
            try:
                P_pv, G_t = microgrid.solar_pvs[j].predict(1.0)
                pv_history[j].append(P_pv)
                pv_irradiances[j].append(G_t)
                print(f"Solar PV {j+1} update: power={P_pv:.2f} W, irradiance={G_t:.2f} W/m^2")
                pv_data.append((P_pv, G_t))
            except Exception as e:
                print(f"Solar PV {j+1} prediction error: {str(e)}")
                pv_data.append((0.0, 0.0))

        city_data = []
        for j in range(microgrid.c):
            try:
                P_city = microgrid.city_grids[j].predict(1.0)
                city_power_history[j].append(P_city)
                print(f"City Grid {j+1} update: power={P_city:.2f} kW")
                city_data.append(P_city)
            except Exception as e:
                print(f"City Grid {j+1} prediction error: {str(e)}")
                city_data.append(0.0)

        load_data = []
        for j in range(microgrid.l):
            try:
                P_load = microgrid.loads[j].demand(1.0)
                load_history[j].append(P_load)
                print(f"Load {j+1} update: demand={P_load:.2f} kW")
                load_data.append(P_load)
            except Exception as e:
                print(f"Load {j+1} prediction error: {str(e)}")
                load_data.append(0.0)

        # Aggregate renewable power
        renew_power = sum(P_t for P_t, _ in turbine_data) + sum(P_pv / 1000 for P_pv, _ in pv_data)

        # Add city grid power to renewables for hybrid
        total_gen_power = renew_power + sum(city_data)
        total_gen_history.append(total_gen_power)

        # Pass through inverters
        inverter_outputs = []
        for inv in microgrid.inverters:
            P_inv_in = total_gen_power / microgrid.r if microgrid.r > 0 else 0
            P_inv_out = inv.convert(P_inv_in)
            inverter_outputs.append(P_inv_out)
        total_inv_power = sum(inverter_outputs)

        # Pass to transformers (calculate input current from power, simplified)
        transformer_data = []
        for j in range(microgrid.m):
            try:
                P_trans_in = total_inv_power / microgrid.m if microgrid.m > 0 else 0
                I_input = np.sqrt(P_trans_in)  # Simplified I = sqrt(P), assume V=1 for unit consistency
                T_t, I_t, R_phys = microgrid.transformers[j].predict(1.0, I_input=I_input)
                transformer_temp_history[j].append(T_t)
                R_pred, R_std = microgrid.uncertainty_handlers[j].update(I_t, T_t)
                risk_history[j].append(R_pred)
                print(f"Transformer {j+1} update: temp={T_t:.2f} K, risk={R_pred:.2f}")
                transformer_data.append((T_t, I_t, R_phys))
            except Exception as e:
                print(f"Transformer {j+1} prediction error: {str(e)}")
                transformer_data.append((0.0, 0.0, 0.0))

        total_trans_power = total_inv_power  # Assume no transformer loss for simplicity

        # Pass through lines to loads
        line_data = []
        total_line_loss = 0
        for j in range(microgrid.i):
            try:
                V, P_loss, I_t = microgrid.lines[j].optimize(1.0)
                total_line_loss += P_loss
                line_data.append((V, P_loss, I_t))
            except Exception as e:
                print(f"Line {j+1} optimization error: {str(e)}")
                line_data.append((np.zeros(microgrid.lines[j].N_x), 0.0, 0.0))
        total_line_power = total_trans_power - total_line_loss

        # Net power for network (after supplying loads)
        total_load = sum(load_data)
        net_power = total_line_power - total_load
        print(f"Total gen: {total_gen_power:.2f} kW, Total load: {total_load:.2f} kW, Net power: {net_power:.2f} kW")
        P_target = np.ones(microgrid.k) * (net_power / microgrid.k if microgrid.k > 0 else 0) * (1.1 if n_intervals % 2 == 0 else 0.9)
        print(f"P_target: {P_target}")
        try:
            V = microgrid.network.optimize(P_target, np.ones(microgrid.k))
        except Exception as e:
            print(f"Network optimization error: {str(e)}")
            V = np.zeros(microgrid.k)
        volt_fig = go.Figure(data=[go.Scatter(x=list(range(microgrid.k)), y=V, mode='lines+markers', name='Voltage (V)')])
        volt_fig.update_layout(title='Optimized Voltages', yaxis_title='Volts')

        wind_figs = [
            go.Figure(data=[
                go.Scatter(x=list(range(len(wind_history[j]))), y=wind_history[j], mode='lines+markers', name='Power (kW)'),
                go.Scatter(x=list(range(len(wind_speeds[j]))), y=wind_speeds[j], mode='lines', name='Wind Speed (m/s)', yaxis='y2')
            ]).update_layout(
                title=f'Turbine {j+1} Power & Wind Speed',
                yaxis_title='Power (kW)',
                yaxis2=dict(title='Wind Speed (m/s)', overlaying='y', side='right')
            ) for j in range(microgrid.n)
        ]

        pv_figs = [
            go.Figure(data=[
                go.Scatter(x=list(range(len(pv_history[j]))), y=pv_history[j], mode='lines+markers', name='Power (W)'),
                go.Scatter(x=list(range(len(pv_irradiances[j]))), y=pv_irradiances[j], mode='lines', name='Irradiance (W/m^2)', yaxis='y2')
            ]).update_layout(
                title=f'Solar PV {j+1} Power & Irradiance',
                yaxis_title='Power (W)',
                yaxis2=dict(title='Irradiance (W/m^2)', overlaying='y', side='right')
            ) for j in range(microgrid.p)
        ]

        city_figs = [
            go.Figure(data=[
                go.Scatter(x=list(range(len(city_power_history[j]))), y=city_power_history[j], mode='lines+markers', name='Power (kW)')
            ]).update_layout(
                title=f'City Grid {j+1} Power',
                yaxis_title='Power (kW)'
            ) for j in range(microgrid.c)
        ]

        total_gen_fig = go.Figure(data=[
            go.Scatter(x=list(range(len(total_gen_history))), y=total_gen_history, mode='lines+markers', name='Total Gen Power (kW)')
        ]).update_layout(
            title='Total Generated Power (Wind + Solar + City Grid)',
            yaxis_title='Power (kW)'
        )

        load_figs = [
            go.Figure(data=[
                go.Scatter(x=list(range(len(load_history[j]))), y=load_history[j], mode='lines+markers', name='Demand (kW)')
            ]).update_layout(
                title=f'Load {j+1} Demand',
                yaxis_title='Demand (kW)'
            ) for j in range(microgrid.l)
        ]

        transformer_figs = [
            go.Figure(data=[
                go.Scatter(x=list(range(len(transformer_temp_history[j]))), y=transformer_temp_history[j], mode='lines+markers', name='Temp (K)'),
                go.Scatter(x=list(range(len(transformer_temp_history[j]))), y=[td[1] for td in transformer_data] * len(transformer_temp_history[j]), mode='markers', name='Current (A)', yaxis='y2')
            ]).update_layout(
                title=f'Transformer {j+1} Temp & Current',
                yaxis_title='Temperature (K)',
                yaxis2=dict(title='Current (A)', overlaying='y', side='right')
            ) for j in range(microgrid.m)
        ]

        electro_figs = [
            go.Figure(data=[
                go.Scatter(x=np.linspace(0, microgrid.lines[j].L, microgrid.lines[j].N_x), y=V, mode='lines', name='Voltage (V)'),
                go.Scatter(x=[0], y=[P_loss], mode='markers', name='Loss (W)', yaxis='y2'),
                go.Scatter(x=[0], y=[I_t], mode='markers', name='Current (A)', yaxis='y3')
            ]).update_layout(
                title=f'Line {j+1} Voltage, Loss & Current',
                yaxis_title='Voltage (V)',
                yaxis2=dict(title='Loss (W)', overlaying='y', side='right'),
                yaxis3=dict(title='Current (A)', overlaying='y', side='right', anchor='free', position=0.95)
            ) for j, (V, P_loss, I_t) in enumerate(line_data)
        ]

        risk_figs = [
            go.Figure(data=[
                go.Scatter(x=list(range(len(risk_history[j]))), y=risk_history[j], mode='lines+markers', name='Risk'),
                go.Scatter(
                    x=list(range(len(risk_history[j]))) + list(range(len(risk_history[j])))[::-1],
                    y=[r + microgrid.uncertainty_handlers[j].update(transformer_data[j][1], transformer_data[j][0])[1] for r in risk_history[j]] +
                      [r - microgrid.uncertainty_handlers[j].update(transformer_data[j][1], transformer_data[j][0])[1] for r in risk_history[j][::-1]],
                    fill='toself', name='Uncertainty'
                )
            ]).update_layout(title=f'Transformer {j+1} Failure Risk', yaxis_title='Risk (0-1)')
            for j in range(microgrid.m)
        ]

        print(f"Dashboard updated in {time.time() - start_time:.2f} seconds")
        print(f"Returning figures: {len(wind_figs)} wind, {len(pv_figs)} pv, {len(city_figs)} city, 1 total gen, {len(load_figs)} load, 1 voltage, {len(transformer_figs)} transformer, {len(electro_figs)} electro, {len(risk_figs)} risk")
        return wind_figs + pv_figs + city_figs + [total_gen_fig] + load_figs + [volt_fig] + transformer_figs + electro_figs + risk_figs

    return app

def main():
    """Main function to initialize and run AGIS."""
    global wind_history, pv_history, city_power_history, risk_history, wind_speeds, pv_irradiances, transformer_temp_history, load_history
    n, turbine_params, p, solar_pv_params, c, city_grid_params, k, network_params, m, transformer_params, i, line_params, r, inverter_params, l, load_params = get_user_inputs()
    microgrid = Microgrid(n, turbine_params, p, solar_pv_params, c, city_grid_params, k, network_params, m, transformer_params, i, line_params, r, inverter_params, l, load_params)
    microgrid.train()

    free_port(8050)
    app = create_dashboard(microgrid)
    print("Starting AGIS application...")
    webbrowser.open('http://127.0.0.1:8050/')
    app.run(host='127.0.0.1', port=8050)

if __name__ == '__main__':
    wind_history = []
    pv_history = []
    city_power_history = []
    risk_history = []
    wind_speeds = []
    pv_irradiances = []
    transformer_temp_history = []
    load_history = []
    total_gen_history = []
    main()