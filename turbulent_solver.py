# -*- coding: utf-8 -*-
"""
Created on Mon Jul 13 19:14:10 2026

@author: Pierre Hanappe

this code aims to compute the semi-empirical swafford solution for a turbulent
boundary layer
The different function described here relate to the step described in swafford paper
, see https://doi.org/10.2514/3.8177

"""

import numpy as np
import matplotlib.pyplot as plt

def Cf(H,Re) :  #computing the friction coefficient according to the method   
    cf = 0.3*np.exp(-1.33*H)/np.log10(Re)**(1.74+0.31*H)
    cf += (1.1E-4)*(np.tanh(4-H/0.875)-1)
    uep = np.sqrt(2/np.abs(cf))
    s= np.abs(cf)/cf
    return cf,s,uep

def UUe2 (H): # computing u/u+ at y/theta = 2
    uue2=(1/1.95)*(np.atanh((8.5-H)/7.5)-0.364)
    return uue2

def UUe5(H):  # computing u/u+ at y/theta = 2
    return 0.155+0.795/np.cosh(0.51*(H-1.95))

def G2 (Re,H): # Compute G(y/theta = 2)
    s,uep=Cf(H,Re)[1],Cf(H,Re)[2]
    return (UUe2(H) - ((s/(0.09*uep))*np.atan(0.18*Re/uep)) ) / (1 - (s*np.pi)/(0.18*uep) )

def G5(Re,H): # Compute G(y/theta = 5)
    s,uep=Cf(H,Re)[1],Cf(H,Re)[2]
    return (UUe5(H) - ((s/(0.09*uep))*np.atan(0.45*Re/uep)) ) / (1 - (s*np.pi)/(0.18*uep) )

def AB(Re,H): #compute the constant a and b
    b=np.log(np.atanh(G2(Re,H )**2 ) / np.atanh(G5(Re,H )**2 ) ) / np.log(2/5) 
    a=np.atanh((G2(Re,H))**2)/2**b
    return a,b

def Up(Re,H,y,theta) : #computes the final u+ and ue+
    """
    Takes boundary layer parameter into account and output the swafford solution
    at a given distance from the wall

    Parameters
    ----------
    Re : float
        Re_theta, equal to Ue*theta/Nu with theta the moment thickness and
        nu the kinematic viscosity of the fluid
    H : float
        shape factor of the boundary layer
    y : float
        distance to the wall, in meters
    theta : float
        moment thickness of the boundary layer

    Returns
    -------
    u+ float
        non dimensonal speed such that u+/ue+ = u/ue 
    ue+ : float
        non dimensional speed at the edge of the boundary layer

    """
    s,uep=Cf(H,Re)[1],Cf(H,Re)[2]
    a,b=AB(Re,H)
    yp=(Re/uep)*(y/theta)
    return (s/0.09)*np.atan(0.09*yp)+(uep-s*np.pi/0.18)*np.sqrt(np.tanh(a*((y/theta))**b)),uep
    
# test

H=np.linspace(1.2, 7.5,50)

Y=np.linspace(0,10,1000)

cf=Cf(H,21500)

uue2 = UUe2(H)

uue5= UUe5(H)

Re=np.linspace(1000, 40000,10000)

uue2t = Up(10000,H,2,1)[0]/Up(10000,H,2,1)[1]

up1,uep1=Up(20000,1.5,Y,2)[0],Up(20000,1.8,Y,2)[1]


up2,uep2=Up(20000,2.5,Y,2)[0],Up(20000,2.5,Y,2)[1]


up3,uep3=Up(1000,2.5,Y,2)[0],Up(1000,2.5,Y,2)[1]


plt.plot(H,uue5,color="Blue")
plt.xlabel("H")
plt.ylabel("U/Ue")
plt.title("U/Ue at y/$theta$ = 5")
plt.show()
plt.xlim(-0.3,1.1)

plt.plot(up1/uep1,Y,label="H = 1.5, Re_theta = 20 000")
plt.plot(up2/uep2,Y,label="H = 2.5, Re_theta = 20 000")
plt.plot(up3/uep3,Y,label="H = 2.5, Re_theta = 1000")
plt.legend()
plt.xlabel("U/Ue")
plt.ylabel("y/theta")
plt.show()







    
