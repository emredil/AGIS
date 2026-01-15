import sys
import json
import os
import subprocess
import webbrowser
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QToolBar, QAction, QStatusBar, QVBoxLayout,
    QGraphicsScene, QGraphicsView, QGraphicsRectItem, QGraphicsEllipseItem,
    QGraphicsLineItem, QMessageBox, QDockWidget, QFormLayout, QLineEdit,
    QDialog, QGridLayout, QPushButton, QLabel
)
from PyQt5.QtGui import QPainter, QPen, QBrush, QColor, QLinearGradient
from PyQt5.QtCore import Qt, QPointF, QRectF
import psutil
import numpy as np
import traceback

class Component:
    def __init__(self, type_, pos, params=None):
        self.type_ = type_
        self.pos = pos
        self.params = params or {}
        self.item = None

class Line:
    def __init__(self, start_component, end_component, params=None):
        self.start_component = start_component
        self.end_component = end_component
        self.params = params or {}
        self.item = None

class NetworkParamsDialog(QDialog):
    def __init__(self, n_nodes, existing_params=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Network Parameters")
        self.n_nodes = n_nodes
        self.layout = QGridLayout()
        self.adj_inputs = []
        self.dist_inputs = []
        self.res_inputs = []

        # Initialize with example values or existing params
        default_adj = existing_params.get('grid_adj', [[0, 1], [1, 0]] if n_nodes >= 2 else [[0] * n_nodes for _ in range(n_nodes)])
        default_dist = existing_params.get('grid_dist', [[0.0, 1000.0], [1000.0, 0.0]] if n_nodes >= 2 else [[0.0] * n_nodes for _ in range(n_nodes)])
        default_res = existing_params.get('R_network', [[0.0, 10.0], [10.0, 0.0]] if n_nodes >= 2 else [[0.0] * n_nodes for _ in range(n_nodes)])

        self.layout.addWidget(QLabel("Adjacency Matrix (0/1)"), 0, 0)
        for i in range(n_nodes):
            row = []
            for j in range(n_nodes):
                edit = QLineEdit(str(default_adj[i][j] if i < len(default_adj) and j < len(default_adj[i]) else 0))
                edit.setFixedWidth(50)
                self.layout.addWidget(edit, i + 1, j + 1)
                row.append(edit)
            self.adj_inputs.append(row)

        self.layout.addWidget(QLabel("Distance Matrix (m)"), n_nodes + 2, 0)
        for i in range(n_nodes):
            row = []
            for j in range(n_nodes):
                edit = QLineEdit(str(default_dist[i][j] if i < len(default_dist) and j < len(default_dist[i]) else 0.0))
                edit.setFixedWidth(50)
                self.layout.addWidget(edit, i + n_nodes + 3, j + 1)
                row.append(edit)
            self.dist_inputs.append(row)

        self.layout.addWidget(QLabel("Resistance Matrix (ohm)"), 2 * n_nodes + 4, 0)
        for i in range(n_nodes):
            row = []
            for j in range(n_nodes):
                edit = QLineEdit(str(default_res[i][j] if i < len(default_res) and j < len(default_res[i]) else 0.0))
                edit.setFixedWidth(50)
                self.layout.addWidget(edit, i + 2 * n_nodes + 5, j + 1)
                row.append(edit)
            self.res_inputs.append(row)

        save_button = QPushButton("Save")
        save_button.clicked.connect(self.accept)
        self.layout.addWidget(save_button, 3 * n_nodes + 6, 0, 1, n_nodes + 1)
        self.setLayout(self.layout)

    def get_matrices(self):
        try:
            adj = [[int(self.adj_inputs[i][j].text()) for j in range(self.n_nodes)] for i in range(self.n_nodes)]
            dist = [[float(self.dist_inputs[i][j].text()) for j in range(self.n_nodes)] for i in range(self.n_nodes)]
            res = [[float(self.res_inputs[i][j].text()) for j in range(self.n_nodes)] for i in range(self.n_nodes)]
            return adj, dist, res
        except ValueError as e:
            print(f"Error in get_matrices: {e}")
            QMessageBox.critical(self, "Error", "Invalid input in matrices. Please enter valid numbers.")
            return None

class AGISCanvas(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.scale(1.0, 1.0)
        self.setBackgroundBrush(self.create_gradient())
        self.components = []
        self.lines = []
        self.selected_item = None
        self.line_start = None
        self.mode = 'select'
        self.network_params = {'grid_adj': [], 'grid_dist': [], 'R_network': []}

    def create_gradient(self):
        gradient = QLinearGradient(0, 0, 0, 600)
        gradient.setColorAt(0, QColor(200, 200, 255))
        gradient.setColorAt(1, QColor(100, 100, 200))
        return QBrush(gradient)

    def get_default_params(self, type_):
        if type_ == 'turbine':
            return {
                'v_mean': 8.0, 'gamma': 0.1, 'sigma': 1.0, 'P_rated': 2000.0,
                'v_cut_in': 3.0, 'v_rated': 12.0, 'v_cut_out': 25.0
            }
        elif type_ == 'solar_pv':
            return {
                'G_mean': 600.0, 'sigma_G': 100.0, 'A': 2.0, 'eta': 0.2,
                'beta': 0.004, 'T_ambient': 298.0
            }
        elif type_ == 'city_grid':
            return {
                'P_mean': 10000.0, 'sigma_P': 500.0
            }
        elif type_ == 'total_gen' or type_ == 'pcc':
            return {
                'description': 'Aggregation point for total generation'
            }
        elif type_ == 'transformer':
            return {
                'I_mean': 10.0, 'sigma_I': 2.0, 'T_inf': 298.0, 'R_thermal': 0.1,
                'k': 50.0, 'rho': 7800.0, 'cp': 500.0, 'h': 10.0
            }
        elif type_ == 'line':
            return {
                'L': 1000.0, 'R_electro': 0.01, 'L_ind': 0.001, 'C': 0.000001, 'N_x': 10
            }
        elif type_ == 'inverter':
            return {
                'eta_inv': 0.95, 'P_max': 5000.0
            }
        elif type_ == 'load':
            return {
                'P_demand': 2000.0, 'sigma_d': 200.0
            }
        elif type_ == 'node':
            return {}  # Nodes have no parameters
        return {}

    def add_component(self, type_, pos):
        try:
            snapped_pos = QPointF(round(pos.x() / 10) * 10, round(pos.y() / 10) * 10)
            params = self.get_default_params(type_)
            component = Component(type_, snapped_pos, params)
            if type_ == 'turbine':
                item = QGraphicsEllipseItem(QRectF(snapped_pos.x() - 20, snapped_pos.y() - 20, 40, 40))
                item.setBrush(QBrush(QColor(0, 255, 0)))
            elif type_ == 'solar_pv':
                item = QGraphicsRectItem(QRectF(snapped_pos.x() - 20, snapped_pos.y() - 20, 40, 40))
                item.setBrush(QBrush(QColor(255, 255, 0)))
            elif type_ == 'city_grid':
                item = QGraphicsEllipseItem(QRectF(snapped_pos.x() - 20, snapped_pos.y() - 20, 40, 40))
                item.setBrush(QBrush(QColor(0, 255, 255)))
            elif type_ in ['total_gen', 'pcc']:
                item = QGraphicsEllipseItem(QRectF(snapped_pos.x() - 30, snapped_pos.y() - 30, 60, 60))
                item.setBrush(QBrush(QColor(0, 128, 255)))  # nice blue
                item.setPen(QPen(QColor(0, 0, 0), 3))
            elif type_ == 'transformer':
                item = QGraphicsRectItem(QRectF(snapped_pos.x() - 20, snapped_pos.y() - 20, 40, 40))
                item.setBrush(QBrush(QColor(0, 0, 255)))
            elif type_ == 'inverter':
                item = QGraphicsRectItem(QRectF(snapped_pos.x() - 20, snapped_pos.y() - 20, 40, 40))
                item.setBrush(QBrush(QColor(128, 128, 128)))
            elif type_ == 'load':
                item = QGraphicsRectItem(QRectF(snapped_pos.x() - 20, snapped_pos.y() - 20, 40, 40))
                item.setBrush(QBrush(QColor(128, 0, 128)))
            else:  # node
                item = QGraphicsRectItem(QRectF(snapped_pos.x() - 15, snapped_pos.y() - 15, 30, 30))
                item.setBrush(QBrush(QColor(255, 0, 0)))
            item.setFlag(item.ItemIsSelectable, True)
            item.setFlag(item.ItemIsMovable, True)
            item.setZValue(1)
            item.setPen(QPen(QColor(0, 0, 0), 2))
            item.setToolTip(f"{type_.replace('_', ' ').title()} at ({snapped_pos.x()}, {snapped_pos.y()})")
            self.scene.addItem(item)
            component.item = item
            self.components.append(component)
            self.selected_item = item
            self.parent().update_property_panel(component)
            self.parent().statusBar().showMessage(f"Added {type_.replace('_', ' ').title()} at ({snapped_pos.x():.0f}, {snapped_pos.y():.0f})")
            return component
        except Exception as e:
            print(f"Error in add_component: {e}")
            traceback.print_exc()
            self.parent().statusBar().showMessage(f"Error adding {type_}: {str(e)}")

    def update_network_matrices(self):
        try:
            n_nodes = sum(1 for c in self.components if c.type_ == 'node')
            if n_nodes < 2:
                self.network_params = {'grid_adj': [], 'grid_dist': [], 'R_network': []}
                self.parent().statusBar().showMessage("Need at least 2 nodes to edit network parameters")
                return
            dialog = NetworkParamsDialog(n_nodes, self.network_params, self)
            if dialog.exec_():
                matrices = dialog.get_matrices()
                if matrices:
                    self.network_params['grid_adj'], self.network_params['grid_dist'], self.network_params['R_network'] = matrices
                    self.parent().statusBar().showMessage("Network parameters updated")
            else:
                self.parent().statusBar().showMessage("Network parameter editing cancelled")
        except Exception as e:
            print(f"Error in update_network_matrices: {e}")
            traceback.print_exc()
            self.parent().statusBar().showMessage(f"Error editing network parameters: {str(e)}")

    def mousePressEvent(self, event):
        try:
            pos = self.mapToScene(event.pos())
            item = self.scene.itemAt(pos, self.transform())
            if self.mode == 'select':
                self.selected_item = item
                if item:
                    for comp in self.components + self.lines:
                        if comp.item == item:
                            self.parent().update_property_panel(comp)
                            self.parent().statusBar().showMessage(f"Selected {comp.type_.replace('_', ' ').title()}")
                            break
                    else:
                        self.parent().clear_property_panel()
                        self.parent().statusBar().showMessage("No component or line selected")
                else:
                    self.parent().clear_property_panel()
                    self.parent().statusBar().showMessage("Canvas selected")
            elif self.mode.startswith('add_'):
                type_ = self.mode.split('_')[1:]
                type_ = '_'.join(type_)
                self.add_component(type_, pos)
                self.mode = 'select'
            elif self.mode == 'draw_line':
                if item and any(comp.item == item for comp in self.components):
                    if not self.line_start:
                        self.line_start = item
                        self.parent().statusBar().showMessage("Select second component to complete the line")
                    else:
                        if item != self.line_start:
                            start_comp = next((comp for comp in self.components if comp.item == self.line_start), None)
                            end_comp = next((comp for comp in self.components if comp.item == item), None)
                            if start_comp and end_comp:
                                params = self.get_default_params('line')
                                line = Line(start_comp, end_comp, params)
                                line_item = QGraphicsLineItem(start_comp.pos.x(), start_comp.pos.y(), end_comp.pos.x(), end_comp.pos.y())
                                line_item.setPen(QPen(QColor(0, 0, 0), 2))
                                line_item.setFlag(line_item.ItemIsSelectable, True)
                                line_item.setZValue(0)
                                line_item.setToolTip(f"Line from {start_comp.type_} to {end_comp.type_}")
                                self.scene.addItem(line_item)
                                line.item = line_item
                                self.lines.append(line)
                                self.selected_item = line_item
                                self.parent().update_property_panel(line)
                                self.parent().statusBar().showMessage(f"Line drawn from {start_comp.type_.replace('_', ' ').title()} to {end_comp.type_.replace('_', ' ').title()}")
                                self.line_start = None
                                self.mode = 'select'
                                if start_comp.type_ == 'node' or end_comp.type_ == 'node':
                                    self.update_network_matrices()
                            else:
                                self.parent().statusBar().showMessage("Invalid components for line")
                        else:
                            self.parent().statusBar().showMessage("Cannot draw line to the same component")
                else:
                    self.parent().statusBar().showMessage("Select a component to start or end the line")
            super().mousePressEvent(event)
        except Exception as e:
            print(f"Error in mousePressEvent: {e}")
            traceback.print_exc()
            self.parent().statusBar().showMessage(f"Error in mouse event: {str(e)}")

    def wheelEvent(self, event):
        try:
            zoom_factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
            self.scale(zoom_factor, zoom_factor)
            self.parent().statusBar().showMessage(f"Zoomed to {self.transform().m11() * 100:.0f}%")
            super().wheelEvent(event)
        except Exception as e:
            print(f"Error in wheelEvent: {e}")
            traceback.print_exc()
            self.parent().statusBar().showMessage(f"Error in zoom: {str(e)}")

    def highlight_nearby(self, pos):
        try:
            for comp in self.components:
                if comp.item:
                    dist = ((pos.x() - comp.pos.x())**2 + (pos.y() - comp.pos.y())**2)**0.5
                    comp.item.setPen(QPen(QColor(255, 255, 0) if dist < 50 else QColor(0, 0, 0), 2))
        except Exception as e:
            print(f"Error in highlight_nearby: {e}")
            traceback.print_exc()

    def mouseMoveEvent(self, event):
        try:
            pos = self.mapToScene(event.pos())
            self.highlight_nearby(pos)
            super().mouseMoveEvent(event)
        except Exception as e:
            print(f"Error in mouseMoveEvent: {e}")
            traceback.print_exc()

class AGISMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AGIS Microgrid Designer")
        self.setGeometry(100, 100, 1200, 800)
        self.canvas = AGISCanvas(self)
        self.setCentralWidget(self.canvas)
        self.setup_ui()
        self.property_dock = QDockWidget("Properties", self)
        self.addDockWidget(Qt.RightDockWidgetArea, self.property_dock)
        self.property_widget = QWidget()
        self.property_layout = QFormLayout()
        self.property_widget.setLayout(self.property_layout)
        self.property_dock.setWidget(self.property_widget)
        self.clear_property_panel()

    def setup_ui(self):
        toolbar = QToolBar("Main Toolbar")
        self.addToolBar(Qt.TopToolBarArea, toolbar)
        toolbar.setMovable(False)
        toolbar.setStyleSheet("QToolBar { border: 1px solid #555; background: #f0f0f0; } QAction { border-radius: 5px; }")
        actions = [
            ("Add Turbine", "add_turbine", "Add a wind turbine to the canvas"),
            ("Add Solar PV", "add_solar_pv", "Add a solar PV panel to the canvas"),
            ("Add City Grid", "add_city_grid", "Add a city grid connection to the canvas"),
            ("Add Total Gen / PCC", "add_total_gen", "Add aggregation point for total generated power"),
            ("Add Transformer", "add_transformer", "Add a transformer to the canvas"),
            ("Add Inverter", "add_inverter", "Add an inverter to the canvas"),
            ("Add Load", "add_load", "Add a load to the canvas"),
            ("Add Node", "add_node", "Add a node to the canvas"),
            ("Draw Line", "draw_line", "Draw a line between components"),
            ("Delete Selected", "delete", "Delete selected component or line"),
            ("Select Mode", "select", "Select and edit components"),
            ("Edit Network", "edit_network", "Edit network parameters"),
            ("Run Simulation", "run", "Run microgrid simulation")
        ]
        for name, mode, tooltip in actions:
            action = QAction(name, self)
            action.setToolTip(tooltip)
            action.triggered.connect(lambda checked, m=mode: self.set_mode(m))
            toolbar.addAction(action)
        self.statusBar().showMessage("Welcome to AGIS Microgrid Designer")

    def set_mode(self, mode):
        try:
            self.canvas.mode = mode
            self.canvas.line_start = None
            if mode == 'delete' and self.canvas.selected_item:
                for comp in self.canvas.components[:]:
                    if comp.item == self.canvas.selected_item:
                        self.canvas.scene.removeItem(comp.item)
                        self.canvas.components.remove(comp)
                        if comp.type_ == 'node':
                            self.canvas.update_network_matrices()
                        self.canvas.selected_item = None
                        self.clear_property_panel()
                        self.statusBar().showMessage("Deleted component")
                        break
                else:
                    for line in self.canvas.lines[:]:
                        if line.item == self.canvas.selected_item:
                            self.canvas.scene.removeItem(line.item)
                            self.canvas.lines.remove(line)
                            if line.start_component.type_ == 'node' or line.end_component.type_ == 'node':
                                self.canvas.update_network_matrices()
                            self.canvas.selected_item = None
                            self.clear_property_panel()
                            self.statusBar().showMessage("Deleted line")
                            break
            elif mode == 'run':
                self.run_simulation()
            elif mode == 'edit_network':
                self.canvas.update_network_matrices()
            else:
                self.statusBar().showMessage(f"Mode: {mode.replace('_', ' ').title()}")
        except Exception as e:
            print(f"Error in set_mode: {e}")
            traceback.print_exc()
            self.statusBar().showMessage(f"Error in mode {mode}: {str(e)}")

    def update_property_panel(self, component):
        try:
            self.clear_property_panel()
            if component.params:
                for key, value in component.params.items():
                    edit = QLineEdit(str(value))
                    edit.textChanged.connect(lambda text, k=key: self.update_param(component, k, text))
                    self.property_layout.addRow(key, edit)
                self.statusBar().showMessage(f"Editing {component.type_.replace('_', ' ').title()} parameters")
            else:
                self.statusBar().showMessage(f"{component.type_.replace('_', ' ').title()} has no editable parameters")
            self.property_dock.setWidget(self.property_widget)
        except Exception as e:
            print(f"Error in update_property_panel: {e}")
            traceback.print_exc()
            self.statusBar().showMessage(f"Error updating properties: {str(e)}")

    def clear_property_panel(self):
        try:
            while self.property_layout.count():
                child = self.property_layout.takeAt(0)
                if child.widget():
                    child.widget().deleteLater()
            self.property_dock.setWidget(self.property_widget)
        except Exception as e:
            print(f"Error in clear_property_panel: {e}")
            traceback.print_exc()

    def update_param(self, component, key, value):
        try:
            if key == 'N_x':
                component.params[key] = int(value)
            else:
                component.params[key] = float(value)
            self.statusBar().showMessage(f"Updated {key} to {value}")
        except ValueError:
            self.statusBar().showMessage(f"Invalid value for {key}")
        except Exception as e:
            print(f"Error in update_param: {e}")
            traceback.print_exc()

    def free_port(self, port=8050):
        try:
            for proc in psutil.process_iter(['pid', 'name']):
                try:
                    for conn in proc.connections():
                        if conn.laddr.port == port:
                            print(f"Terminating process {proc.pid} using port {port}")
                            proc.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except Exception as e:
            print(f"Error in free_port: {e}")
            traceback.print_exc()

    def run_simulation(self):
        try:
            config = {
                'n_turbines': sum(1 for c in self.canvas.components if c.type_ == 'turbine'),
                'turbines': [c.params for c in self.canvas.components if c.type_ == 'turbine'],
                'n_solar_pv': sum(1 for c in self.canvas.components if c.type_ == 'solar_pv'),
                'solar_pv': [c.params for c in self.canvas.components if c.type_ == 'solar_pv'],
                'n_city_grids': sum(1 for c in self.canvas.components if c.type_ == 'city_grid'),
                'city_grids': [c.params for c in self.canvas.components if c.type_ == 'city_grid'],
                'k_nodes': sum(1 for c in self.canvas.components if c.type_ == 'node'),
                'network': {
                    'grid_adj': self.canvas.network_params['grid_adj'] or self.create_adjacency_matrix(),
                    'grid_dist': self.canvas.network_params['grid_dist'] or self.create_distance_matrix(),
                    'R_network': self.canvas.network_params['R_network'] or self.create_resistance_matrix()
                },
                'm_transformers': sum(1 for c in self.canvas.components if c.type_ == 'transformer'),
                'transformers': [c.params for c in self.canvas.components if c.type_ == 'transformer'],
                'i_lines': len(self.canvas.lines),
                'lines': [line.params for line in self.canvas.lines],
                'r_inverters': sum(1 for c in self.canvas.components if c.type_ == 'inverter'),
                'inverters': [c.params for c in self.canvas.components if c.type_ == 'inverter'],
                'l_loads': sum(1 for c in self.canvas.components if c.type_ == 'load'),
                'loads': [c.params for c in self.canvas.components if c.type_ == 'load']
            }
            config_path = os.path.join(os.path.dirname(__file__), 'config.json')
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=4)
            self.statusBar().showMessage(f"Saved configuration to {config_path}")
            agis_path = os.path.join(os.path.dirname(__file__), 'AGIS.py')
            self.free_port(8050)
            result = subprocess.run(
                [sys.executable, agis_path, config_path],
                check=True,
                capture_output=True,
                text=True
            )
            print(f"Subprocess output: {result.stdout}")
            webbrowser.open('http://127.0.0.1:8050/')
            self.statusBar().showMessage("Simulation running, dashboard opened")
        except PermissionError as e:
            error_msg = f"Permission denied writing config.json to {config_path}. Check directory permissions."
            print(error_msg)
            QMessageBox.critical(self, "Error", error_msg)
            self.statusBar().showMessage("Simulation failed: Permission denied")
        except IOError as e:
            error_msg = f"IO error writing config.json to {config_path}: {str(e)}"
            print(error_msg)
            QMessageBox.critical(self, "Error", error_msg)
            self.statusBar().showMessage("Simulation failed: IO error")
        except subprocess.CalledProcessError as e:
            error_msg = f"Failed to run AGIS.py: {e.stderr}\nEnsure AGIS.py and config.json are in {os.path.dirname(agis_path)}"
            print(error_msg)
            QMessageBox.critical(self, "Error", error_msg)
            self.statusBar().showMessage("Simulation failed")
        except FileNotFoundError:
            error_msg = f"AGIS.py not found at {agis_path}"
            print(error_msg)
            QMessageBox.critical(self, "Error", error_msg)
            self.statusBar().showMessage("Simulation failed")
        except Exception as e:
            print(f"Error in run_simulation: {e}")
            traceback.print_exc()
            QMessageBox.critical(self, "Error", f"Unexpected error: {str(e)}")
            self.statusBar().showMessage("Simulation failed")

    def create_adjacency_matrix(self):
        try:
            nodes = [c for c in self.canvas.components if c.type_ == 'node']
            n = len(nodes)
            adj = [[0] * n for _ in range(n)]
            for line in self.canvas.lines:
                start_idx = next((i for i, c in enumerate(nodes) if c == line.start_component), None)
                end_idx = next((i for i, c in enumerate(nodes) if c == line.end_component), None)
                if start_idx is not None and end_idx is not None:
                    adj[start_idx][end_idx] = adj[end_idx][start_idx] = 1
            return adj
        except Exception as e:
            print(f"Error in create_adjacency_matrix: {e}")
            traceback.print_exc()
            return [[0]]

    def create_distance_matrix(self):
        try:
            nodes = [c for c in self.canvas.components if c.type_ == 'node']
            n = len(nodes)
            dist = [[0.0] * n for _ in range(n)]
            for line in self.canvas.lines:
                start_idx = next((i for i, c in enumerate(nodes) if c == line.start_component), None)
                end_idx = next((i for i, c in enumerate(nodes) if c == line.end_component), None)
                if start_idx is not None and end_idx is not None:
                    dx = line.start_component.pos.x() - line.end_component.pos.x()
                    dy = line.start_component.pos.y() - line.end_component.pos.y()
                    distance = (dx**2 + dy**2)**0.5
                    dist[start_idx][end_idx] = dist[end_idx][start_idx] = distance
            return dist
        except Exception as e:
            print(f"Error in create_distance_matrix: {e}")
            traceback.print_exc()
            return [[0.0]]

    def create_resistance_matrix(self):
        try:
            nodes = [c for c in self.canvas.components if c.type_ == 'node']
            n = len(nodes)
            res = [[0.0] * n for _ in range(n)]
            for line in self.canvas.lines:
                start_idx = next((i for i, c in enumerate(nodes) if c == line.start_component), None)
                end_idx = next((i for i, c in enumerate(nodes) if c == line.end_component), None)
                if start_idx is not None and end_idx is not None:
                    res[start_idx][end_idx] = res[end_idx][start_idx] = line.params.get('R_electro', 0.01) * line.params.get('L', 1000)
            return res
        except Exception as e:
            print(f"Error in create_resistance_matrix: {e}")
            traceback.print_exc()
            return [[0.0]]

if __name__ == '__main__':
    try:
        app = QApplication(sys.argv)
        window = AGISMainWindow()
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        print(f"Error in main: {e}")
        traceback.print_exc()