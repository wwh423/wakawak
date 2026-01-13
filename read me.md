



# **Dataset Setup: MulSen-BiPA**

## **Dataset Overview**

The MulSen-BiPA dataset represents the first synchronized multi-spectral measurement collection for biological particle viability assessment. The complete dataset comprises:

· 130 experimental conditions (5 biological particle types × 26 viability gradients)

· 320-second synchronized recordings at 10 Hz sampling rate

· Four spectral channels: Visible (532 nm), Near-IR (1064 nm), Mid-IR (2.5-25 μm), Far-IR (8-14 μm)

· Approximately 23,400 temporal samples with 93,600 individual data points

dataset link: wuwenhao_wsh@nudt.edu.en ask me for the request 

## **Biological Samples**

| **Code** | **Species**        | **Domain** |
| -------- | ------------------ | ---------- |
| AN       | Moniliaceae strain | Fungi      |
| AO       | Moniliaceae strain | Fungi      |
| BB       | Cordyceps strain   | Fungi      |
| GL       | Ganoderma lucidum  | Fungi      |
| BA       | Bacillus spores    | Bacteria   |

## **Data Acquisition Setup**

### **Sensor Configuration:**

· Visible (532 nm): Diode-pumped solid-state laser (50 mW) with silicon photodetectors at 90° scattering angles

· Near-IR (1064 nm): Similar laser setup with appropriate photodetectors

· Mid-IR (2.5-25 μm): Cooled mercury cadmium telluride detectors with blackbody source (Mikron M315, 800°C)

· Far-IR (8-14 μm): Microbolometer thermal cameras (FLIR A655sc)

### **Environmental Chamber Parameters:**

· Stochastic airflow: 0.5-3.2 m/s

· Humidity control: 45-65%

· Temperature variation: ±1°C

· Background aerosol loading: 10-50 particles/cm³

· Biological particle concentration: 100-500 particles/cm³ via collision nebulization









# **Minimum Requirements:**

· CPU: Intel Core i5 or equivalent AMD processor

· RAM: 8 GB minimum, 16 GB recommended

· GPU: NVIDIA GPU with CUDA support (GTX 1060 or better)

· Storage: 50 GB free disk space

### **Edge Deployment (NVIDIA Jetson Nano):**

· 4 GB RAM, 128-core Maxwell GPU

· Power consumption: <10W

· Inference latency: 12.3 ms per sample

## **Software Requirements**

· Python 3.8 or higher

· PyTorch 1.12.0 or higher

· CUDA 11.3 or higher

· NumPy, SciPy, matplotlib for data processing

· scikit-learn for evaluation metrics
