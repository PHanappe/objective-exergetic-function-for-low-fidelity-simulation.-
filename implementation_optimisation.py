# -*- coding: utf-8 -*-
"""
Created on Mon Jul 13 14:34:24 2026

@author: Pierre Hanappe

Here you will find the code I used to generate my graphics

Case A designates M = 0.3 and a transitional boundary layer

Case B designates M = 0.3 and a fully turbulent boundary layer

Case C designates M = 0.7 and a fully turbulent boundary layer
"""

import aerosandbox as asb
import aerosandbox.numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import Xfoil_Complete_Solver as X_CS
import Complete_Solver as CS

mach = 0.3
naca_0012 = asb.Airfoil("naca0012")
initial_guess_airfoil = asb.KulfanAirfoil("naca0012")
initial_guess_airfoil.name = "Initial Guess (NACA0012)"
kulfan_to_airfoil=initial_guess_airfoil.to_airfoil()
np_up=naca_0012.LE_index()
plt.plot(naca_0012.coordinates[:,0],naca_0012.coordinates[:,1],'+',label = "airfoil coordinates point")
plt.legend()
plt.xlim(0,1)
plt.ylim(-0.3,0.3)

initial_guess_airfoil.draw()

#%% parsing Xfoil data

naca0012 = asb.Airfoil("naca0012")

aero = naca0012.get_aero_from_neuralfoil(
    alpha=0,
    Re=3000000,
    mach=0.3,
)

df = pd.read_csv('XFoil_naca0012_turbulent/naca0012_turb.dat', sep='\s+')
upper_Xfoil_index,lower_Xfoil_index = X_CS.Xfoil_index_finder(df)

Xfoil_phi_up , Xfoil_phi_down = X_CS.get_Xfoil_angle_from_geometry(df)

np_up=naca0012.LE_index()
naca0012_angles=CS.get_angle_from_geometry(naca0012)

LE_index = X_CS.LE_index_finder(df)

plt.plot(naca0012.coordinates[:np_up,0],naca0012_angles[0],"o",label="NeuralFoil angle")
plt.xlabel("X/C")
plt.ylabel("Airfoil slope (rad)")
plt.plot(df["x"][:LE_index],Xfoil_phi_up,"+",label="XFoil angle")
plt.legend()
plt.show()

aero_dict=CS.analyze_dictionary(aero)
naca0012_index=CS.index_finder(naca_0012)
naca0012_angles=CS.get_angle_from_geometry(naca0012)
upper_sensor_angle, lower_sensor_angle = CS.sensor_angle(naca0012_angles, naca0012_index) 

#%% Case A computation - Transitional BL

df_tr = pd.read_csv('XFoil_naca0012_transitional/naca0012_a0tr.dat', sep='\s+')

#computing XFoil results
TE_index = X_CS.TE_index_finder(df_tr)
l=len(df_tr)

Results_tr_XFoil = X_CS.Xfoil_Turb_Airfoil_Computation (df=df_tr,upper_sensor_angle=Xfoil_phi_up, lower_sensor_angle = Xfoil_phi_down, M0 = 0.3, Rho0 = 0.53,Ps0 = 45800, cv=720, gamma=1.4,Ts0 = 300)
list_Xfoil_Eu, list_Xfoil_Ev, list_Xfoil_Ep,list_Xfoil_e_m, list_Xfoil_e_t,list_Xfoil_A = Results_tr_XFoil[1] #dimensional results
nd_Xfoil_Eu, nd_Xfoil_Ev, nd_Xfoil_Ep, nd_Xfoil_e_m, nd_Xfoil_e_t,nd_Xfoil_A = Results_tr_XFoil[0] #non-dimensional results

# summing exergy value on the upper and lower side for XFoil data
nd_Xfoil_upper = []
nd_Xfoil_lower = []
nd__Xfoil_tot = []

for i in Results_tr_XFoil[0] :
    nd_Xfoil_upper.append(i[:LE_index])
    nd_Xfoil_lower.append(i[LE_index:TE_index])
    
nd_Xfoil_upper = np.array(nd_Xfoil_upper)
nd_Xfoil_lower = np.array(nd_Xfoil_lower)
nd_Xfoil_tot = nd_Xfoil_upper + nd_Xfoil_lower

Xfoil_upper = []
Xfoil_lower = []
Xfoil_tot=[]
for i in Results_tr_XFoil[1] :
    Xfoil_upper.append(i[:LE_index])
    Xfoil_lower.append(i[LE_index:TE_index])
    
Xfoil_upper=np.array(Xfoil_upper)
Xfoil_lower=np.array(Xfoil_lower)
Xfoil_tot=Xfoil_upper+Xfoil_lower

# getting BL data from NeuralFoil
aero = naca0012.get_aero_from_neuralfoil(
    alpha=0,
    Re=3000000,
    mach=0.3,
    xtr_upper=0.645,
    xtr_lower=0.645,
    n_crit = 20,
    model_size="xxxlarge"
)

aero_dict=CS.analyze_dictionary(aero)

#computing the exergy value from NeuralFoil
Results_tr = CS.Transitional_Airfoil_Computation (aero_dict, upper_sensor_angle, lower_sensor_angle, 0.3, 0.53, 45800, 720, 1.4, 300)

# summing exergy value on the upper and lower side for NeuralFoil data
upper = []
lower = []
for i in Results_tr[1]:
    upper.append(i[:32])
    lower.append(i[32:])
upper=np.array(upper)
lower=np.array(lower)

tot = upper + lower

nd_upper = []
nd_lower = []
for i in Results_tr[0]:
    nd_upper.append(i[:32])
    nd_lower.append(i[32:])
nd_upper=np.array(nd_upper)
nd_lower=np.array(nd_lower)

nd_tot = nd_upper + nd_lower

# Plotting mechanical exergy terms 
X=np.linspace(0,1,32) 
inverted_X=df_tr["x"][:LE_index]
Xfoil_X=inverted_X.iloc[::-1]
Xfoil_X_wake = df_tr["x"][TE_index:l]

# Plotting non-dimensional NeuralFoil exergy
plt.plot(X,nd_tot[0],'r+',label = "Xfoil Eu")
plt.plot(X,nd_tot[1],'g+',label = "Xfoil Ev")
plt.plot(X,nd_tot[2],'b+', label = "Xfoil Ep")
plt.plot(X,nd_tot[3],'k+', label = "Xfoil Em")

# Plotting non-dimensional XFoil exergy
plt.plot(Xfoil_X,nd_Xfoil_tot[0],'r',label = "Xfoil Eu")
plt.plot(Xfoil_X,nd_Xfoil_tot[1],'g',label = "Xfoil Ev")
plt.plot(Xfoil_X,nd_Xfoil_tot[2],'b', label = "Xfoil Ep")
plt.plot(Xfoil_X,nd_Xfoil_tot[3],'k', label = "Xfoil Em")

# Plotting non-dimensional XFoil wake exergy
plt.plot(Xfoil_X_wake,nd_Xfoil_Eu[TE_index:],'r')
plt.plot(Xfoil_X_wake,nd_Xfoil_Ev[TE_index:],'g')
plt.plot(Xfoil_X_wake,nd_Xfoil_Ep[TE_index:],'b')
plt.plot(Xfoil_X_wake,nd_Xfoil_e_m[TE_index:],'k')
plt.legend()
plt.xlabel("X/C")
plt.ylabel("dc")
plt.title("non-dimensional mechanical exergy - case A")
plt.show()

# Plotting thermal exergy Case A
plt.plot(X,nd_tot[4],'+',label = "Neuralfoil eth")
plt.plot(Xfoil_X,nd_Xfoil_tot[4],'r',label = "Xfoil eth")
plt.legend()
plt.xlabel("X/C")
plt.ylabel("dc")
plt.title("non-dimensional thermal exergy - case A")
plt.plot(Xfoil_X_wake,nd_Xfoil_e_t[TE_index:],'r')
plt.legend()
plt.xlim(-0.01,1.5)
plt.show()

# Plotting anergy Case A
plt.plot(X,nd_tot[5],'+',label="Neuralfoil Anergy")
plt.plot(Xfoil_X,nd_Xfoil_tot[5],label="Xfoil Anergy")
plt.plot(Xfoil_X_wake,nd_Xfoil_A[TE_index:],'r')
plt.xlabel("X/C")
plt.ylabel("dc")
plt.title("non-dimensional anergy - case A")
plt.legend()
plt.ylim(0,50)
plt.legend()
plt.show()

#%% Comparison with paper Case A - transitional BL

bg_img = plt.imread('Paper_figures/paper_results_tr.png')  
bg_width, bg_xlim, bg_ylim = 4, (-0.01, 1.5), (-16, 16)

# Create a figure with the same aspect ratio and scale as the image.
figsize = (bg_width, bg_width * bg_img.shape[0] / bg_img.shape[1])
fig, axes = plt.subplots(nrows=1, ncols=1, figsize=figsize)
# Adjust padding of foreground plot to padding of background image
plt.subplots_adjust(left=0.11, right=.95, top=0.98, bottom=0.1) 

axes.patch.set_alpha(0)  # Make new figure's area transparent
axes.set_xlim(bg_xlim)  # Adjust limits to background's limits
axes.set_ylim(bg_ylim)

axes.plot(Xfoil_X,nd_Xfoil_tot[0],'y--',label = "Xfoil Eu")
axes.plot(Xfoil_X,nd_Xfoil_tot[1],'b--',label = "Xfoil Ev")
axes.plot(Xfoil_X,nd_Xfoil_tot[2],'c--', label = "Xfoil Ep")
axes.plot(Xfoil_X,nd_Xfoil_tot[3],'m--', label = "Xfoil Em")

axes.plot(Xfoil_X_wake,nd_Xfoil_Eu[TE_index:],'y--')
axes.plot(Xfoil_X_wake,nd_Xfoil_Ev[TE_index:],'b--')
axes.plot(Xfoil_X_wake,nd_Xfoil_Ep[TE_index:],'c--')
axes.plot(Xfoil_X_wake,nd_Xfoil_e_m[TE_index:],'m--')

axes.plot(X,nd_tot[0],'y+',label = "Xfoil Eu")
axes.plot(X,nd_tot[1],'b+',label = "Xfoil Ev")
axes.plot(X,nd_tot[2],'c+', label = "Xfoil Ep")
axes.plot(X,nd_tot[3],'m+', label = "Xfoil Em")

axes.grid(False)
plt.axis(False)

background_ax = plt.axes([0, 0, 1, 1])  # Create dummy subplot for background
background_ax.set_zorder(-1)  # Set background subplot behind the other
background_ax.imshow(bg_img, aspect='auto')  # Show background image
plt.axis('off')  # Turn off axes that surround the background

#%% Comparison with paper thermal exergy case A

bg_img = plt.imread('Paper_figures/thermal exergy transitional.png')  
bg_width, bg_xlim, bg_ylim = 4, (-0.01, 1.5), (-0.025, 0.175)

# Create a figure with the same aspect ratio and scale as the image.
figsize = (bg_width, bg_width * bg_img.shape[0] / bg_img.shape[1])
fig, axes = plt.subplots(nrows=1, ncols=1, figsize=figsize)
# Adjust padding of foreground plot to padding of background image
plt.subplots_adjust(left=0.22, right=.975, top=.97, bottom=0.15) 

axes.patch.set_alpha(0)  # Make new figure's area transparent
axes.set_xlim(bg_xlim)  # Adjust limits to background's limits
axes.set_ylim(bg_ylim)

axes.plot(Xfoil_X,nd_Xfoil_tot[4],'y--',label = "Xfoil Eu")
axes.plot(Xfoil_X_wake,nd_Xfoil_e_t[TE_index:],'y--')
axes.plot(X,nd_tot[4],'y+',label = "Neuralfoil e_t")

axes.grid(False)
plt.axis(False)
    
background_ax = plt.axes([0, 0, 1, 1])  # Create dummy subplot for background
background_ax.set_zorder(-1)  # Set background subplot behind the other
background_ax.imshow(bg_img, aspect='auto')  # Show background image
plt.axis('off')  # Turn off axes that surround the background

#%% Comparison with paper Anergy Case A

bg_img = plt.imread('Paper_figures/transitional anergy.png')  
bg_width, bg_xlim, bg_ylim = 4, (-0.01, 1.5), (-1, 41)

# Create a figure with the same aspect ratio and scale as the image.
figsize = (bg_width, bg_width * bg_img.shape[0] / bg_img.shape[1])
fig, axes = plt.subplots(nrows=1, ncols=1, figsize=figsize)
# Adjust padding of foreground plot to padding of background image
plt.subplots_adjust(left=0.15, right=.98, top=0.97, bottom=0.17) 

axes.patch.set_alpha(0)  # Make new figure's area transparent
axes.set_xlim(bg_xlim)  # Adjust limits to background's limits
axes.set_ylim(bg_ylim)

axes.plot(Xfoil_X[50:],nd_Xfoil_tot[5][50:],'y--',label = "Xfoil Anergy")
axes.plot(Xfoil_X_wake,nd_Xfoil_A[TE_index:],'y--')
axes.plot(X[20:],nd_tot[5][20:],'y+',label = "Neuralfoil Anergy")

axes.grid(False)
plt.axis(False)
    
background_ax = plt.axes([0, 0, 1, 1])  # Create dummy subplot for background
background_ax.set_zorder(-1)  # Set background subplot behind the other
background_ax.imshow(bg_img, aspect='auto')  # Show background image
plt.axis('off')  # Turn off axes that surround the background

#%% Fully Turbulent Rans simulation

Eu_Turb = np.array([26.4,25.72,27.3,37.8,56.6,78,112.2,159.1,240.2,457])

Ep_Turb = [0,0,16.7,33.48,46,58,55.3,3.39,-43.8,-447]

Ue=[124.1,123.3,121,118.24,115.4,112.7,109.8,106.5,102.2,95.1]

Rhoe=[0.522,0.523,0.5239,0.525,0.527,0.528,0.529,0.5311,0.5331,0.5360]

Delta = [1.81,3.63,5.10,6.90,8.82,10.32,12.50,14.82,17.62,20.7]

Delta=np.array(Delta)

Delta=Delta*0.001

#finding the airfoil slope at each RANS sensor location 
upper_index=[]
lower_index=[]
np_up=naca0012.LE_index()
upper_x_coordinates=naca0012.coordinates[:np_up,0]
lower_x_coordinates=naca0012.coordinates[np_up:,0]
for i in range(11):
    up_x=np.argmin(np.abs(upper_x_coordinates - i/10))
    upper_index.append(up_x)
    low_x=np.argmin(np.abs(lower_x_coordinates -i/10))
    lower_index.append(low_x)

# Computing the inviscid exergy terms
inviscid_Eu=[]
inviscid_Ep=[]

for i in range (10):
    phi=naca0012_angles[0][upper_index[i+1]]
    Eu_star= (1/2)*Rhoe[i]*((Ue[i]*np.cos(phi)-104)**2)*Ue[i]*np.cos(phi)*Delta[i]
    inviscid_Eu.append(Eu_star)

inviscid_Eu=np.array(inviscid_Eu)
    
Rans_X=np.linspace(0.1,1,10)

# Computing the defect axial exergy
Defect_Eu=Eu_Turb-inviscid_Eu

# Non-dimensionalising RANS results
nd_total = Eu_Turb/((1/2)*0.53*1*(104**3))*1e4
nd_inviscid = inviscid_Eu/((1/2)*0.53*1*(104**3))*1e4
nd_Rans_Eu = Defect_Eu/((1/2)*0.53*1*(104**3))*1e4

# Plotting axial exergy
plt.plot(Rans_X,nd_total,'y',label = "Eu")
plt.plot(Rans_X,nd_Rans_Eu,"r",label="defect Eu")
plt.plot(Rans_X,nd_inviscid,'k',label = "inviscid Eu")
plt.ylabel("pc")
plt.xlabel("X/C")
plt.title("non-dimensional turbulent results")
plt.legend(prop = {'size' :15},loc='upper left')
plt.xlim(0,1.1)
plt.show()

#Comparing RANS results with XFoil's and NeuralFoil's
plt.plot(Rans_X,nd_Rans_Eu,"r",label="RANS Results")
plt.plot(Xfoil_X,nd_Xfoil_Eu[:LE_index],'r--',label = "Xfoil Eu")
plt.plot(X,nd_tot[0],'r+',label = "Neuralfoil Eu")
plt.ylabel("pc")
plt.xlabel("X/C")
plt.title("non-dimensional turbulent results")
plt.legend(prop = {'size' :15},loc='upper left')
plt.xlim(0,1.1)
plt.show()
#%% Case B - Fully turbulent computation

df_turb = pd.read_csv('XFoil_naca0012_turbulent/naca0012_turb.dat', sep='\s+') #reading XFoil BL data

#computing XFoil results
Results_Turb_Xfoil = X_CS.Xfoil_Turb_Airfoil_Computation (df=df_turb,upper_sensor_angle=Xfoil_phi_up, lower_sensor_angle = Xfoil_phi_down, M0 = 0.3, Rho0 = 0.53,Ps0 = 45800, cv=720, gamma=1.4,Ts0 = 300)

list_Xfoil_Eu, list_Xfoil_Ev, list_Xfoil_Ep,list_Xfoil_e_m, list_Xfoil_e_t,list_Xfoil_A = Results_Turb_Xfoil[1] #dimensional results
nd_Xfoil_Eu, nd_Xfoil_Ev, nd_Xfoil_Ep, nd_Xfoil_e_m, nd_Xfoil_e_t,nd_Xfoil_A = Results_Turb_Xfoil[0] #non-dimensional results

# summing exergy value on the upper and lower side for XFoil data
nd_Xfoil_upper=[]
nd_Xfoil_lower=[]
nd__Xfoil_tot=[]


for i in Results_Turb_Xfoil[0] :
    nd_Xfoil_upper.append(i[:LE_index])
    nd_Xfoil_lower.append(i[LE_index:TE_index])
    
nd_Xfoil_upper = np.array(nd_Xfoil_upper)
nd_Xfoil_lower = np.array(nd_Xfoil_lower)
nd_Xfoil_tot = nd_Xfoil_upper + nd_Xfoil_lower

Xfoil_upper = []
Xfoil_lower = []
Xfoil_tot=[]
for i in Results_Turb_Xfoil[1] :
    Xfoil_upper.append(i[:LE_index])
    Xfoil_lower.append(i[LE_index:TE_index])
    
Xfoil_upper=np.array(Xfoil_upper)
Xfoil_lower=np.array(Xfoil_lower)
Xfoil_tot=Xfoil_upper+Xfoil_lower


# getting BL data from NeuralFoil
naca0012 = asb.Airfoil("naca0012") 

aero = naca0012.get_aero_from_neuralfoil(
    alpha=0,
    Re=3000000,
    mach=0.3,
    xtr_upper=0.1,
    xtr_lower=0.1,
    model_size="xxxlarge"
)

aero_dict=CS.analyze_dictionary(aero)

#computing the exergy value from NeuralFoil
Results_Turb = CS.Turb_Airfoil_Computation (aero_dict, upper_sensor_angle, lower_sensor_angle, 0.3, 0.53, 45800, 720, 1.4, 300)

#summing NeuralFoil data on the upper and lower side
upper = []
lower = []
for i in Results_Turb[1]:
    upper.append(i[:32])
    lower.append(i[32:])
upper=np.array(upper)
lower=np.array(lower)

tot = upper + lower

nd_upper = []
nd_lower = []
for i in Results_Turb[0]:
    nd_upper.append(i[:32])
    nd_lower.append(i[32:])
nd_upper=np.array(nd_upper)
nd_lower=np.array(nd_lower)

nd_tot = nd_upper + nd_lower
    
# Plotting mechanical exergy
X=np.linspace(0,1,32) 

# Plotting XFoil exergy
plt.plot(Xfoil_X,Xfoil_tot[0],'r',label = "Xfoil Eu")
plt.plot(Xfoil_X,Xfoil_tot[1],'g',label = "Xfoil Ev")
plt.plot(Xfoil_X,Xfoil_tot[2],'b', label = "Xfoil Ep")
plt.plot(Xfoil_X,Xfoil_tot[3],'k', label = "Xfoil Em")

# Plotting XFoil wake exergy
plt.plot(Xfoil_X_wake,list_Xfoil_Eu[TE_index:],'r')
plt.plot(Xfoil_X_wake,list_Xfoil_Ev[TE_index:],'g')
plt.plot(Xfoil_X_wake,list_Xfoil_Ep[TE_index:],'b')
plt.plot(Xfoil_X_wake,list_Xfoil_e_m[TE_index:],'k')

# Plotting NeuralFoil exergy
plt.plot(X,tot[0],'r+',label = "Neuralfoil Eu")
plt.plot(X,tot[1],'g+', label = "Neuralfoil Ev")
plt.plot(X,tot[2],'b+', label = "Neuralfoil Ep")
plt.plot(X,tot[3],'k+', label = "neuralfoil Em")
plt.ylabel("W")
plt.xlabel("X/C")
plt.title("case B results")
plt.legend(prop = {'size' :5},loc='lower left')
plt.show()

# Plotting XFoil non-dimensional exergy
plt.plot(Xfoil_X,nd_Xfoil_tot[0],'r',label = "Xfoil Eu")
plt.plot(Xfoil_X,nd_Xfoil_tot[1],'g',label = "Xfoil Ev")
plt.plot(Xfoil_X,nd_Xfoil_tot[2],'b', label = "Xfoil Ep")
plt.plot(Xfoil_X,nd_Xfoil_tot[3],'k', label = "Xfoil Em")

# Plotting XFoil wake non-dimensional exergy
plt.plot(Xfoil_X_wake,nd_Xfoil_Eu[TE_index:],'r')
plt.plot(Xfoil_X_wake,nd_Xfoil_Ev[TE_index:],'g')
plt.plot(Xfoil_X_wake,nd_Xfoil_Ep[TE_index:],'b')
plt.plot(Xfoil_X_wake,nd_Xfoil_e_m[TE_index:],'k')

# Plotting NeuralFoil non-dimensional exergy
plt.plot(X,nd_tot[0],'r+',label = "Neuralfoil Eu")
plt.plot(X,nd_tot[1],'g+', label = "Neuralfoil Ev")
plt.plot(X,nd_tot[2],'b+', label = "Neuralfoil Ep")
plt.plot(X,nd_tot[3],'k+', label = "neuralfoil Em")
plt.ylabel("pc")
plt.xlabel("X/C")
plt.title("non-dimensional mechanical exergy - case B")
plt.legend(prop = {'size' :5},loc='lower left')
plt.xlabel("X/C")
plt.ylabel("dc")
plt.show()

# Plotting thermal exergy Case B
plt.plot(X,nd_tot[4],'+',label = "Neuralfoil eth")
plt.plot(Xfoil_X,nd_Xfoil_tot[4],'r',label = "Xfoil eth")
plt.plot(Xfoil_X_wake,nd_Xfoil_e_t[TE_index:],'r')
plt.xlabel("X/C")
plt.ylabel("dc")
plt.title("non-dimensional thermal exergy - case B")
plt.legend()
plt.xlim(-0.01,1.5)
plt.show()

# Plotting anergy Case B
plt.plot(X,nd_tot[5],'+',label="Neuralfoil Anergy")
plt.plot(Xfoil_X,nd_Xfoil_tot[5],label="Xfoil Anergy")
plt.xlabel("X/C")
plt.ylabel("dc")
plt.title("non-dimensional anergy - case B")
plt.plot(Xfoil_X_wake,nd_Xfoil_A[TE_index:],'r')
plt.legend()
plt.xlim(-0.01,1.5)
plt.ylim(-0.01,95)
plt.show()

#%% comparison with paper - Mechanical exergy - Case B

bg_img = plt.imread('Paper_figures/paper_results.png')  
bg_width, bg_xlim, bg_ylim = 4, (-0.01, 1.5), (-27, 32)

# Create a figure with the same aspect ratio and scale as the image.

figsize = (bg_width, bg_width * bg_img.shape[0] / bg_img.shape[1])
fig, axes = plt.subplots(nrows=1, ncols=1, figsize=figsize)
# Adjust padding of foreground plot to padding of background image
plt.subplots_adjust(left=0.053, right=.98, top=0.972, bottom=0.06) 

axes.patch.set_alpha(0)  # Make new figure's area transparent
axes.set_xlim(bg_xlim)  # Adjust limits to background's limits
axes.set_ylim(bg_ylim)

axes.plot(Xfoil_X,nd_Xfoil_tot[0],'y--',label = "Xfoil Eu")
axes.plot(Xfoil_X,nd_Xfoil_tot[1],'b--',label = "Xfoil Ev")
axes.plot(Xfoil_X,nd_Xfoil_tot[2],'c--', label = "Xfoil Ep")
axes.plot(Xfoil_X,nd_Xfoil_tot[3],'m--', label = "Xfoil Em")

axes.plot(Xfoil_X_wake,nd_Xfoil_Eu[TE_index:],'y--')
axes.plot(Xfoil_X_wake,nd_Xfoil_Ev[TE_index:],'b--')
axes.plot(Xfoil_X_wake,nd_Xfoil_Ep[TE_index:],'c--')
axes.plot(Xfoil_X_wake,nd_Xfoil_e_m[TE_index:],'m--')

axes.plot(X,nd_tot[0],'y+',label = "Xfoil Eu")
axes.plot(X,nd_tot[1],'b+',label = "Xfoil Ev")
axes.plot(X,nd_tot[2],'c+', label = "Xfoil Ep")
axes.plot(X,nd_tot[3],'m+', label = "Xfoil Em")

axes.plot(Rans_X,nd_Rans_Eu*2,"yx-",label="RANS Results") #the *2 factor comes from summing the upper of lower side

axes.grid(False)
plt.axis(False)
    
background_ax = plt.axes([0, 0, 1, 1])  # Create dummy subplot for background
background_ax.set_zorder(-1)  # Set background subplot behind the other
background_ax.imshow(bg_img, aspect='auto')  # Show background image
plt.axis('off')  # Turn off axes that surround the background

#%% Comparison with paper - Thermal exergy - Case B

bg_img = plt.imread('Paper_figures/thermal exergy.png')  
bg_width, bg_xlim, bg_ylim = 4, (-0.01, 1.5), (-0.1, 0.4)

# Create a figure with the same aspect ratio and scale as the image.
figsize = (bg_width, bg_width * bg_img.shape[0] / bg_img.shape[1])
fig, axes = plt.subplots(nrows=1, ncols=1, figsize=figsize)

# Adjust padding of foreground plot to padding of background image
plt.subplots_adjust(left=0.16, right=.955, top=1.0, bottom=0.12) 

axes.patch.set_alpha(0)  # Make new figure's area transparent
axes.set_xlim(bg_xlim)  # Adjust limits to background's limits
axes.set_ylim(bg_ylim)
axes.plot(Xfoil_X,nd_Xfoil_tot[4],'y--',label = "Xfoil Eu")
axes.plot(Xfoil_X_wake,nd_Xfoil_e_t[TE_index:],'y--')

axes.plot(X,nd_tot[4],'y+',label = "Neuralfoil e_t")

axes.grid(False)
plt.axis(False)

background_ax = plt.axes([0, 0, 1, 1])  # Create dummy subplot for background
background_ax.set_zorder(-1)  # Set background subplot behind the other
background_ax.imshow(bg_img, aspect='auto')  # Show background image
plt.axis('off')  # Turn off axes that surround the background

#%% Comparison with paper - Anergy - Case B

bg_img = plt.imread('Paper_figures/anergy subsonic.png')  
bg_width, bg_xlim, bg_ylim = 4, (-0.01, 1.5), (-1, 93)

# Create a figure with the same aspect ratio and scale as the image.
figsize = (bg_width, bg_width * bg_img.shape[0] / bg_img.shape[1])
fig, axes = plt.subplots(nrows=1, ncols=1, figsize=figsize)

# Adjust padding of foreground plot to padding of background image
plt.subplots_adjust(left=0.15, right=.98, top=0.97, bottom=0.17) 

axes.patch.set_alpha(0)  # Make new figure's area transparent
axes.set_xlim(bg_xlim)  # Adjust limits to background's limits
axes.set_ylim(bg_ylim)
axes.plot(Xfoil_X[:],nd_Xfoil_tot[5][:],'y--',label = "Xfoil Anergy")
axes.plot(Xfoil_X_wake,nd_Xfoil_A[TE_index:],'y--')
axes.plot(X[:],nd_tot[5][:],'y+',label = "Neuralfoil Anergy")

axes.grid(False)
plt.axis(False)

background_ax = plt.axes([0, 0, 1, 1])  # Create dummy subplot for background
background_ax.set_zorder(-1)  # Set background subplot behind the other
background_ax.imshow(bg_img, aspect='auto')  # Show background image
plt.axis('off')  # Turn off axes that surround the background

#%% Case C - M07 comparison

df_turb = pd.read_csv('naca0012_m07.dat', sep='\s+')

Results_Turb_Xfoil = X_CS.Xfoil_Turb_Airfoil_Computation (df=df_turb,upper_sensor_angle=Xfoil_phi_up, lower_sensor_angle = Xfoil_phi_down, M0 = 0.7, Rho0 = 0.53,Ps0 = 45800, cv=720, gamma=1.4,Ts0 = 300)

list_Xfoil_Eu, list_Xfoil_Ev, list_Xfoil_Ep,list_Xfoil_e_m, list_Xfoil_e_t,list_Xfoil_A = Results_Turb_Xfoil[1]
nd_Xfoil_Eu, nd_Xfoil_Ev, nd_Xfoil_Ep, nd_Xfoil_e_m, nd_Xfoil_e_t,nd_Xfoil_A = Results_Turb_Xfoil[0]

# summing exergy value on the upper and lower side for XFoil data
nd_Xfoil_upper=[]
nd_Xfoil_lower=[]
nd__Xfoil_tot=[]
for i in Results_Turb_Xfoil[0] :
    nd_Xfoil_upper.append(i[:LE_index])
    nd_Xfoil_lower.append(i[LE_index:TE_index])
    
nd_Xfoil_upper = np.array(nd_Xfoil_upper)
nd_Xfoil_lower = np.array(nd_Xfoil_lower)
nd_Xfoil_tot = nd_Xfoil_upper + nd_Xfoil_lower


# Getting NeuralFoil Data
naca0012 = asb.Airfoil("naca0012")

aero = naca0012.get_aero_from_neuralfoil(
    alpha=0,
    Re=3000000,
    mach=0.3,
    xtr_upper=0.1,
    xtr_lower=0.1,
    model_size="xxxlarge"
)

aero_dict=CS.analyze_dictionary(aero)

#computing the exergy value from NeuralFoil
Results_Turb = CS.Turb_Airfoil_Computation (aero_dict, upper_sensor_angle, lower_sensor_angle, 0.3, 0.53, 45800, 720, 1.4, 300)


#summing NeuralFoil data on the upper and lower side
upper = []
lower = []
for i in Results_Turb[1]:
    upper.append(i[:32])
    lower.append(i[32:])
upper=np.array(upper)
lower=np.array(lower)

tot = upper + lower

nd_upper = []
nd_lower = []
for i in Results_Turb[0]:
    nd_upper.append(i[:32])
    nd_lower.append(i[32:])
nd_upper=np.array(nd_upper)
nd_lower=np.array(nd_lower)

nd_tot = nd_upper + nd_lower
    

#plotting the mechanical exergy terms
plt.ylim(-35,37)
plt.xlim(-0.01,1.5)

# plotting XFoil data
plt.plot(Xfoil_X,nd_Xfoil_tot[0],'r',label = "Xfoil Eu")
plt.plot(Xfoil_X,nd_Xfoil_tot[1],'g',label = "Xfoil Ev")
plt.plot(Xfoil_X,nd_Xfoil_tot[2],'b', label = "Xfoil Ep")
plt.plot(Xfoil_X,nd_Xfoil_tot[3],'k', label = "Xfoil Em")

# plotting XFoil wake data
plt.plot(Xfoil_X_wake,nd_Xfoil_Eu[TE_index:],'r')
plt.plot(Xfoil_X_wake,nd_Xfoil_Ev[TE_index:],'g')
plt.plot(Xfoil_X_wake,nd_Xfoil_Ep[TE_index:],'b')
plt.plot(Xfoil_X_wake,nd_Xfoil_e_m[TE_index:],'k')

# plotting NeuralFoil data
plt.plot(X,nd_tot[0],'r+',label = "neuralfoil Eu")
plt.plot(X,nd_tot[1],'g+',label = "neuralfoil Ev")
plt.plot(X,nd_tot[2],'b+', label = "neuralfoil Ep")
plt.plot(X,nd_tot[3],'k+', label = "neuralfoil Em")

plt.locator_params(nbins=18)
plt.ylabel("pc")
plt.xlabel("X/C")
plt.title("non-dimensional mechanical exergy - Case C")
plt.legend(prop = {'size' :5},loc='lower left')
plt.show()

# Plotting thermal exergy Case C
plt.plot(X,nd_tot[4],'+',label = "Neuralfoil eth")
plt.plot(Xfoil_X,nd_Xfoil_tot[4],'r',label = "Xfoil eth")
plt.plot(Xfoil_X_wake,nd_Xfoil_e_t[TE_index:],'r')
plt.legend()
plt.title("non-dimensional thermal exergy - case C")
plt.xlim(-0.01,1.5)
plt.show()

# Plotting anergy Case C
plt.plot(X,nd_tot[5],'+',label="Neuralfoil Anergy")
plt.plot(Xfoil_X,nd_Xfoil_tot[5],label="Xfoil Anergy")
plt.plot(Xfoil_X_wake,nd_Xfoil_A[TE_index:],'r')
plt.legend()
plt.title("non-dimensional anergy - case C")
plt.xlim(-0.01,1.5)
plt.ylim(-0.01,95)
plt.show()

#%% comparison with paper - Case C - m07

bg_img = plt.imread('Paper_figures/paper_results_m07.png')  
bg_width, bg_xlim, bg_ylim = 4, (-0.01, 1.5), (-35, 37)

# Create a figure with the same aspect ratio and scale as the image.
figsize = (bg_width, bg_width * bg_img.shape[0] / bg_img.shape[1])
fig, axes = plt.subplots(nrows=1, ncols=1, figsize=figsize)

# Adjust padding of foreground plot to padding of background image
plt.subplots_adjust(left=0.11, right=.97, top=0.95, bottom=0.08) 

axes.patch.set_alpha(0)  # Make new figure's area transparent
axes.set_xlim(bg_xlim)  # Adjust limits to background's limits
axes.set_ylim(bg_ylim)
axes.plot(Xfoil_X,nd_Xfoil_tot[0],'y--',label = "Xfoil Eu")
axes.plot(Xfoil_X,nd_Xfoil_tot[1],'b--',label = "Xfoil Ev")
axes.plot(Xfoil_X,nd_Xfoil_tot[2],'c--', label = "Xfoil Ep")
axes.plot(Xfoil_X,nd_Xfoil_tot[3],'m--', label = "Xfoil Em")
axes.plot(Xfoil_X_wake,nd_Xfoil_Eu[TE_index:],'y--')
axes.plot(Xfoil_X_wake,nd_Xfoil_Ev[TE_index:],'b--')
axes.plot(Xfoil_X_wake,nd_Xfoil_Ep[TE_index:],'c--')
axes.plot(Xfoil_X_wake,nd_Xfoil_e_m[TE_index:],'m--')

axes.plot(X,nd_tot[0],'y+',label = "Xfoil Eu")
axes.plot(X,nd_tot[1],'b+',label = "Xfoil Ev")
axes.plot(X,nd_tot[2],'c+', label = "Xfoil Ep")
axes.plot(X,nd_tot[3],'m+', label = "Xfoil Em")

axes.grid(False)
plt.axis(False)
# Optionally, turn off axes, as we already have them from
# the background and they will not match perfectly:

background_ax = plt.axes([0, 0, 1, 1])  # Create dummy subplot for background
background_ax.set_zorder(-1)  # Set background subplot behind the other
background_ax.imshow(bg_img, aspect='auto')  # Show background image
plt.axis('off')  # Turn off axes that surround the background

#%% Comparison with paper - thermal exergy - Case C

bg_img = plt.imread('Paper_figures/transsonic thermal exergy.png')  
bg_width, bg_xlim, bg_ylim = 4, (-0.01, 1.5), (-1, 2.6)

# Create a figure with the same aspect ratio and scale as the image.
figsize = (bg_width, bg_width * bg_img.shape[0] / bg_img.shape[1])
fig, axes = plt.subplots(nrows=1, ncols=1, figsize=figsize)
# Adjust padding of foreground plot to padding of background image
plt.subplots_adjust(left=0.19, right=.98, top=.97, bottom=0.1) 

axes.patch.set_alpha(0)  # Make new figure's area transparent
axes.set_xlim(bg_xlim)  # Adjust limits to background's limits
axes.set_ylim(bg_ylim)
axes.plot(Xfoil_X,nd_Xfoil_tot[4],'y--',label = "Xfoil Eu")
axes.plot(Xfoil_X_wake,nd_Xfoil_e_t[TE_index:],'y--')
axes.plot(X,nd_tot[4],'y+',label = "Neuralfoil e_t")

axes.grid(False)
plt.axis(False)
    
background_ax = plt.axes([0, 0, 1, 1])  # Create dummy subplot for background
background_ax.set_zorder(-1)  # Set background subplot behind the other
background_ax.imshow(bg_img, aspect='auto')  # Show background image
plt.axis('off')  # Turn off axes that surround the background

#%% Comparison with paper - Anergy - Case C

bg_img = plt.imread('Paper_figures/transsonic anergy.png')  
bg_width, bg_xlim, bg_ylim = 4, (-0.01, 1.5), (-1, 100)

# Create a figure with the same aspect ratio and scale as the image.
figsize = (bg_width, bg_width * bg_img.shape[0] / bg_img.shape[1])
fig, axes = plt.subplots(nrows=1, ncols=1, figsize=figsize)
# Adjust padding of foreground plot to padding of background image
plt.subplots_adjust(left=0.165, right=.95, top=0.97, bottom=0.17) 
axes.patch.set_alpha(0)  # Make new figure's area transparent
axes.set_xlim(bg_xlim)  # Adjust limits to background's limits
axes.set_ylim(bg_ylim)
axes.plot(Xfoil_X[:],nd_Xfoil_tot[5][:],'y--',label = "Xfoil Anergy")
axes.plot(Xfoil_X_wake,nd_Xfoil_A[TE_index:],'y--')
axes.plot(X[:],nd_tot[5][:],'y+',label = "Neuralfoil Anergy")

axes.grid(False)
plt.axis(False)
    
background_ax = plt.axes([0, 0, 1, 1])  # Create dummy subplot for background
background_ax.set_zorder(-1)  # Set background subplot behind the other
background_ax.imshow(bg_img, aspect='auto')  # Show background image
plt.axis('off')  # Turn off axes that surround the background

#%% PER

f = 1/(86) #1/Cd with Cd multiplide by 10E4
f_Xfoil = 1/85.4

plt.plot(X,1-(nd_tot[5])*f,'+',label="Neuralfoil PER")
plt.plot(Xfoil_X,1-(nd_Xfoil_tot[5][:])*f_Xfoil,label="Xfoil PER")
plt.plot(Xfoil_X_wake,1-(nd_Xfoil_A[TE_index:])*f_Xfoil,'r')
plt.legend()
plt.ylim(-0.1,1.1)
plt.xlabel("x/C")
plt.ylabel("1-A/(D*Vinf)")
plt.show()



