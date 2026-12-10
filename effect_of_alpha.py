# -*- coding: utf-8 -*-
"""

@author: Pierre Hanappe

Here you will find the code I used to generate the graphics comparing the 
effect of angle of attack on NeuralFoil and XFoil prediction


"""

#%% BL parameters plotting - Transitional BL - M = 0.3 

import aerosandbox as asb
import aerosandbox.numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import Xfoil_Complete_Solver as X_CS
import Complete_Solver as CS

naca_0012 = asb.Airfoil("naca0012")

aero = naca_0012.get_aero_from_neuralfoil(
    alpha=0,
    Re=3000000,
    mach=0.3,
    model_size = "xxxlarge"
)

aero_dict=CS.analyze_dictionary(aero)

df = pd.read_csv('XFoil_naca0012_transitional/naca0012_a0tr.dat', sep='\s+') #reading XFoil BL data
LE_index = X_CS.LE_index_finder(df)

X=np.linspace(0,1,32) 

# Plotting the shape factor
plt.plot(df["x"][:LE_index],df["H"][:LE_index],'-',label="Xfoil")
plt.plot(X,aero_dict["upper_bl_H"],'+',label="Neuralfoil")
plt.ylabel("H")
plt.xlabel("X/C")
plt.title("transitional H - Case A")
plt.legend()
plt.show()

# Plotting the BL edge velocity
plt.plot(df["x"][:LE_index],df["Ue/Vinf"][:LE_index],'-',label="Xfoil")
plt.plot(X,aero_dict["upper_bl_ue/vinf"],'+',label="Neuralfoil")
plt.ylabel("Ue/Vinf")
plt.xlabel("X/C")
plt.title("transitional edge velocity - Case A")
plt.legend()
plt.show()

# Plotting the moment thickness
plt.plot(df["x"][:LE_index],df["Theta"][:LE_index],'-',label="Xfoil")
plt.plot(X,aero_dict["upper_bl_theta"],'+',label="Neuralfoil")
plt.title("transitional momentum thickness - Case A")
plt.ylabel("theta")
plt.xlabel("X/C")
plt.legend()
plt.show()

#%% BL parameters plotting - Fully turbulent BL - M = 0.3

aero = naca_0012.get_aero_from_neuralfoil(
    alpha=0,
    Re=3000000,
    mach=0.3,
    xtr_upper=0.001,
    xtr_lower=0.001,
    model_size="xxxlarge"
)

aero_dict=CS.analyze_dictionary(aero)
df_turb = pd.read_csv('XFoil_naca0012_turbulent/naca0012_turb.dat', sep='\s+')

plt.plot(df_turb["x"][:LE_index],df_turb["H"][:LE_index],'-',label="Xfoil")
plt.plot(X,aero_dict["upper_bl_H"],'+',label="Neuralfoil")
plt.ylabel("H")
plt.xlabel("X/C")
plt.title("fully turbulent H - Case B")
plt.legend()
plt.show()

plt.plot(df["x"][:LE_index],df_turb["Ue/Vinf"][:LE_index],'-',label="Xfoil")
plt.plot(X,aero_dict["upper_bl_ue/vinf"],'+',label="Neuralfoil")
plt.ylabel("Ue/Vinf")
plt.xlabel("X/C")
plt.title("fully turbulent edge velocity - Case B")
plt.legend()
plt.show()

plt.plot(df["x"][:LE_index],df_turb["Theta"][:LE_index],'-',label="Xfoil")
plt.plot(X,aero_dict["upper_bl_theta"],'+',label="Neuralfoil")
plt.title("fully turbulent theta - Case B")
plt.ylabel("theta")
plt.xlabel("X/C")
plt.legend()
plt.show()

#%% BL parameters plotting - Fully Turbulent BL - M = 0.7

aero = naca_0012.get_aero_from_neuralfoil(
    alpha=0,
    Re=3000000,
    mach=0.7,
    xtr_upper=0.001,
    xtr_lower=0.001,
    model_size="xxxlarge"
)

aero_dict=CS.analyze_dictionary(aero)
df_turb = pd.read_csv('naca0012_m07.dat', sep='\s+')

plt.plot(df_turb["x"][:LE_index],df_turb["H"][:LE_index],'-',label="Xfoil")
plt.plot(X,aero_dict["upper_bl_H"],'+',label="Neuralfoil")
plt.ylabel("H")
plt.xlabel("X/C")
plt.title("fully turbulent H - Case C")
plt.legend()
plt.show()

plt.plot(df["x"][:LE_index],df_turb["Ue/Vinf"][:LE_index],'-',label="Xfoil")
plt.plot(X,aero_dict["upper_bl_ue/vinf"],'+',label="Neuralfoil")
plt.ylabel("Ue/Vinf")
plt.xlabel("X/C")
plt.title("fully turbulent edge velocity - Case C")
plt.legend()
plt.show()

plt.plot(df["x"][:LE_index],df_turb["Theta"][:LE_index],'-',label="Xfoil")
plt.plot(X,aero_dict["upper_bl_theta"],'+',label="Neuralfoil")
plt.title("fully turbulent theta - Case C")
plt.ylabel("theta")
plt.xlabel("X/C")
plt.legend()
plt.show()


factorturb=[]

#%% Comparing the shape factor between XFoil and NeuralFoil for a fully turbulent BL

# Generating Neuralfoil results
aero = naca_0012.get_aero_from_neuralfoil(
    alpha=11,
    Re=3000000,
    mach=0.3,
    xtr_upper=0.001,
    xtr_lower=0.001,
    model_size="xxxlarge"
)
aero_dict=CS.analyze_dictionary(aero)

# Taking XFoil results
df_turb = pd.read_csv('XFoil_naca0012_turbulent/naca0012_a11.dat', sep='\s+')

# Generating a list that allows to compare XFoil data with NeuralFoil's
XFoilH = []
np_up=naca_0012.LE_index()
upper_x_coordinates = df_turb["x"][:LE_index]
for i in range(32): #Finding XFoil data closest to NeuralFoil 32 sensors
    up_x=np.argmin(np.abs(upper_x_coordinates - X[i]))
    XFoilH.append(df_turb["H"][up_x])
XFoilH = np.array(XFoilH)

# Plotting NeuralFoil and XFoil shape factor
plt.plot(df_turb["x"][:LE_index],df_turb["H"][:LE_index],'-',label="Xfoil")
plt.plot(X,XFoilH,"+")
plt.plot(X,aero_dict["upper_bl_H"],"+",label="NeuralFoil")
plt.legend()
plt.ylabel("H")
plt.xlabel("X/C")
plt.show()

# Averaging the shape factor between X/C = 0.2 and X/C = 0.8
avg_NeuralFoil_H = np.mean(aero_dict["upper_bl_H"][6:26]) 
avg_XFoil_H = np.mean(XFoilH[6:26])

# Storing the ratio between XFoil average H and Neuralfoil average H
factor = avg_XFoil_H/avg_NeuralFoil_H
factorturb.append(factor)

plt.plot(factorturb)

#%% Data obtained turbulent regime

factorturb = [np.float64(1.0230271828409556),
 np.float64(1.0343147156110508),
 np.float64(1.0362498346474887),
 np.float64(1.0329620964527828),
 np.float64(1.0218227570561602),
 np.float64(1.034373164098554),
 np.float64(1.0309979794880784),
 np.float64(1.0411032555583437),
 np.float64(1.0597282479814616),
 np.float64(1.0752189689928964),
 np.float64(1.0869899760620583),
 np.float64(1.0999062163645874)]

factortr=[]

#%% Comparing the shape factor between XFoil and NeuralFoil for a transitional BL

aero = naca_0012.get_aero_from_neuralfoil(
    alpha=11,
    Re=3000000,
    mach=0.3,
    model_size="xxxlarge"
)

aero_dict=CS.analyze_dictionary(aero)
df_tr = pd.read_csv('XFoil_naca0012_transitional/naca0012_a11tr.dat', sep='\s+')

# Generating a list that allows to compare XFoil data with NeuralFoil's
XFoilH = []
np_up=naca_0012.LE_index()
upper_x_coordinates = df_tr["x"][:LE_index]
for i in range(32): #Finding XFoil data closest to NeuralFoil 32 sensors
    up_x=np.argmin(np.abs(upper_x_coordinates - X[i]))
    XFoilH.append(df_tr["H"][up_x])
XFoilH = np.array(XFoilH)

# Plotting NeuralFoil and XFoil shape factor
plt.plot(df_tr["x"][:LE_index],df_tr["H"][:LE_index],'-',label="Xfoil")
plt.plot(X,XFoilH,"b+")
plt.plot(X,aero_dict["upper_bl_H"],"r+",label="NeuralFoil")
plt.xlabel("X/C")
plt.ylabel("H")
plt.legend()
plt.show()

# Averaging the shape factor between X/C = 0.2 and X/C = 0.8
avg_NeuralFoil_H = np.mean(aero_dict["upper_bl_H"][6:26]) 
avg_XFoil_H = np.mean(XFoilH[6:26])

# Storing the ratio between XFoil average H and Neuralfoil average H
factor = avg_XFoil_H/avg_NeuralFoil_H
factortr.append(factor)

plt.plot(factortr)

#%% Data obtained transitional BL 

factortr = [np.float64(1.0107378092418815),
 np.float64(1.0160524203273535),
 np.float64(1.0228498369827579),
 np.float64(1.0193309445233654),
 np.float64(1.0434539291774398),
 np.float64(1.0453815363300256),
 np.float64(1.0497076216772048),
 np.float64(1.0556575132010508),
 np.float64(1.0605839300271804),
 np.float64(1.0664459963749453),
 np.float64(1.0741399132249416),
 np.float64(1.0867122520487704)]

#%% Comparing the shape factor between XFoil and NeuralFoil for the dae11

factordae11 = []
dae11 = asb.Airfoil("dae11")
aero = dae11.get_aero_from_neuralfoil(
    alpha=11,
    Re=3000000,
    mach=0.3,
    model_size="xxxlarge"
)

aero_dict=CS.analyze_dictionary(aero)
df_dae11 = pd.read_csv('XFoil_dae11/dae11_a11tr.dat', sep='\s+')
LE_index = X_CS.LE_index_finder(df_dae11)

# Generating a list that allows to compare XFoil data with NeuralFoil's
XFoilH = []
np_up=dae11.LE_index()
upper_x_coordinates = df_dae11["x"][:LE_index]
for i in range(32): #Finding XFoil data closest to NeuralFoil 32 sensors
    up_x=np.argmin(np.abs(upper_x_coordinates - X[i]))
    XFoilH.append(df_dae11["H"][up_x])
XFoilH = np.array(XFoilH)

plt.plot(df_dae11["x"][:LE_index],df_dae11["H"][:LE_index],'-',label="Xfoil")
plt.plot(X,XFoilH,"b+")
plt.plot(X,aero_dict["upper_bl_H"],"r+",label="NeuralFoil")
plt.legend()
plt.xlabel("X/C")
plt.ylabel("H")
plt.show()

# Averaging the shape factor between X/C = 0.2 and X/C = 0.8
avg_NeuralFoil_H = np.mean(aero_dict["upper_bl_H"][7:26]) 
avg_XFoil_H = np.mean(XFoilH[7:26])

# Storing the ratio between XFoil average H and Neuralfoil average H
factor = avg_XFoil_H/avg_NeuralFoil_H
factordae11.append(factor)

plt.plot(factordae11)

#%% Storing the data dae11

factordae11 = [np.float64(1.0376451328072331),
 np.float64(1.0275280663657271),
 np.float64(1.0235084929915383),
 np.float64(1.0290336799227515),
 np.float64(1.0628996524795908),
 np.float64(1.0737892212500966),
 np.float64(1.0788308111478622),
 np.float64(1.0857041502822338),
 np.float64(1.0878772277307598),
 np.float64(1.1715763330938707),
 np.float64(1.4042499389958596),
 np.float64(1.60508889592085)]

#%% Plotting of the effect of alpha

plt.plot(factordae11,"m+-",label = "transitional boundary layer dae11")
plt.plot(factortr,"g+-",label="transitional boundary layer naca0012")
plt.xlabel("alpha")
plt.ylabel("XFoil average H / NeuralFoil average H")
plt.legend()
plt.ylim(1,1.15)
plt.show()

plt.plot(factorturb,"r+-",label="turbulent boundary layer naca0012")
plt.plot(factortr,"g+-",label="transitional boundary layer naca0012")
plt.xlabel("alpha")
plt.ylabel("XFoil average H / NeuralFoil average H")
plt.legend()
plt.ylim(1,1.15)
plt.show()

#%% Comparison of confidence factor and discrepancy between XFoil and NeuralFoil

aero = naca_0012.get_aero_from_neuralfoil(
    alpha=11,
    Re=3000000,
    mach=0.3,
    xtr_upper=0.001,
    xtr_lower=0.001,
    model_size="xxxlarge"
)

#confidencenaca0012turb.append(aero["analysis_confidence"][0])

#%% Storing the confidence factor for each alpha

confidencedae11 = [0.96218627,
 0.97361115,
 0.97112167,
 0.97011608,
 0.97558881,
 0.80941844,
 0.59852468,
 0.80746319,
 0.95689071,
 0.96851489,
 0.94583261,
 0.91323836]

confidencenaca0012tr = [np.float64(0.9693952909102894),
 np.float64(0.9717625581790149),
 np.float64(0.9745400151048595),
 np.float64(0.9731411546985171),
 np.float64(0.970537203370133),
 np.float64(0.9689281383949184),
 np.float64(0.970588514750751),
 np.float64(0.9692239796134134),
 np.float64(0.9760731229317581),
 np.float64(0.9832608984437664),
 np.float64(0.9885765570306313),
 np.float64(0.9918859510358022)]

confidencenaca0012turb = [np.float64(0.9075660648050287),
 np.float64(0.8936708238703928),
 np.float64(0.86190902813789),
 np.float64(0.8318226510952548),
 np.float64(0.7822698410746869),
 np.float64(0.7077898231789441),
 np.float64(0.6736168989089135),
 np.float64(0.6766229270658654),
 np.float64(0.5937680000076682),
 np.float64(0.5250198318509566),
 np.float64(0.4573471741466258),
 np.float64(0.4033239919021403)]

#%% Plotting the data

plt.plot(confidencedae11,factordae11,"+",label="dae11 transitional")
plt.plot(confidencenaca0012tr,factortr,"+",label="naca 0012 fully turbulent")
plt.plot(confidencenaca0012turb,factorturb,"+",label="naca 0012 transitional")
plt.legend()
plt.xlabel("analysis confidence")
plt.ylabel("H_XFoil/H_NeuralFoil")