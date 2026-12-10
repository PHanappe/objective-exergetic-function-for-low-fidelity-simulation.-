# -*- coding: utf-8 -*-
"""


@author: Pierre Hanappe
This package contain the functions that solve for the exergy parameter in neuralfoil
"""

import pandas as pd
import Exergy_Params as ex_param
import numpy as np

#%% Data extraction function

def LE_index_finder(df):
    """
    finds the index of the point describing the leading edge of the aerofoil 

    Parameters
    ----------
    df : pandas dataframe
        dataframe containing the coordinates of the Aerofoil's geometry

    Returns
    -------
    int
        the index of the leading edge

    """
    for i in range(len(df["s"]-1)):
        if df["x"][i]<df["x"][i+1] :
            return i
    return "no leading edge found"

def TE_index_finder(df):
    """
    finds the index of the point describing the trailing edge of the aerofoil 

    Parameters
    ----------
    df : pandas dataframe
        dataframe containing the coordinates of the Aerofoil's geometry

    Returns
    -------
    int
        the index of the trailing edge

    """
    for i in range(len(df["s"]-1)):
        if df["x"][i]>1 :
            return i
    return "no trailing edge found"

def Xfoil_index_finder(df):
    """
    finds the nearest points of an airfoil geometry to each NeuralFoil's BL sensor and 
    returns their index

    Parameters
    ----------
    df : Pandas dataframe 
        dataframe containing two series, one for x coordinates and one for y coordinates


    Returns
    -------
    upper_index : list
        list containing the index of the closest point of each 32 sensor on
        the upper side of the Airfoil
    
    lower_index : list
        list containing the index of the closest point of each 32 sensor on
        the lower side of the Airfoil

    """
    upper_index=[]
    lower_index=[]
    np_up= LE_index_finder(df)
    upper_x_coordinates = df["x"][:np_up]
    lower_x_coordinates = df["x"][np_up]
    for i in range(32):
        up_x=np.argmin(np.abs(upper_x_coordinates - i/32))
        upper_index.append(up_x)
        low_x=np.argmin(np.abs(lower_x_coordinates -i/32))
        lower_index.append(low_x)
    return upper_index,lower_index

def get_Xfoil_angle_from_geometry(df):
    """
    takes the geometry of an airfoil and gives its slope at each coordinates in radians

    Parameters
    ----------
    airfoil : aerosandbox Airfoil object
       
    Returns
    -------
    phi_up : numpy array
        contains the slope of the upper side of the eairfoil in radians
    phi_down : numpy array
        contains the slope of the lower side of the eairfoil in radians

    """
    np_up= LE_index_finder(df)
    l=len(df["s"][:])
    phi_up=[]
    phi_down=[]
    phi= 0.0
    for i in range(np_up):
        if i == 0 :
            dy=df["y"][i+1]-df["y"][i]
            dx=df["x"][i+1]-df["x"][i]
        else :
            dy=df["y"][i+1]-df["y"][i-1]
            dx=df["x"][i+1]-df["x"][i-1]
        phi= np.atan(dy/dx)
        phi_up.append(phi)
    for i in range(np_up,l):
        if i==l-1 :
            dy=df["y"][i]-df["y"][i-1]
            dx=df["x"][i]-df["x"][i-1]
        else :
            dy=df["y"][i+1]-df["y"][i-1]
            dx=df["x"][i+1]-df["x"][i-1]
        phi= np.atan(dy/dx)
        phi_down.append(phi)
    
    return phi_up,phi_down

#%% Actual exergy computations functions

def Xfoil_Tr_Airfoil_Computation(df, top_xtr, bot_xtr, upper_sensor_angle, lower_sensor_angle, M0, Rho0, Ps0, cv, gamma, Ts0):
    """
    Takes NeuralFoil BL informations in a transitional BL and output exergy 
    values at each sensor point
    
    Parameters
    ----------
    df : pandas dataframe
        dataframe containing the coordinates and BL property at each point of
        the aerofoil
    top_xtr : float
        position of the laminar/turbulent transition of the BL on the upper side
    bot_xtr : float
        position of the laminar/turbulent transition of the BL on the bottom side
    upper_sensor_angle : list
        list containing the slope of the airfoil at each point on the upper side
        of the aerofoil
    lower_sensor_angle : list
        list containing the slope of the airfoil at each point on the lower side of the aerofoil
    M0 : float
        Freestream Mach
    Rho0 : float
        Freestream temperature
    Ps0 : float
        Freestream pressure
    cv : float
        specific heat capacity of the fluid
    gamma : float
        specific heat ratio of the fluid
    Ts0 : float
        freestream temperature

    Returns
    -------
    A tuple containing two different tuple :
    the first tuple contains the non-dimensional exergetic value
    and the second the dimensional exergetic values
    As described in Bourreau-Tirel paper those value 
    are arranged in arrays wich  contain respectively : 
        Eu : Axial Exergy
        Ev : Transverse Exergy
        Ep : Pressure Exergy
        e_m : mechanical exergy
        e_th : thermal exergy
        A : anergy
    
    """
    list_Eu = []
    list_Ev = []
    list_Ep = []
    list_e_th = []
    list_A = []
    
    U0 = M0*347
    
    np_up = LE_index_finder(df)
    np_trailing = TE_index_finder(df)
    l = len(df["s"][:])
    
    for i in range(np_up-1,-1,-1):

        U0 = M0*347
        Ue_U0 = df['Ue/Vinf'][i]
        Me = M0*Ue_U0
        H = df['H'][i]
        Ue = U0*Ue_U0
        theta = df['Theta'][i]
        x = df["x"][i]
        Rhoe = Rho0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (1/(gamma-1))
        Tse = Ts0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) 
        Pse = Ps0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (gamma/(gamma-1)) 
    
        if x < top_xtr :
            K,M,k,m,Q,C,E,E_prime,A_prime = ex_param.complete_laminar(H,Me,Ue,Rhoe,Tse,x,Ps0,Pse,M0)
        else :
            K,M,k,m,Q,C,E,E_prime,A_prime =  ex_param.complete_turbulent(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0)
        
        phi=upper_sensor_angle[i]
                
        Eu=-(K/2)*(np.cos(phi)**4) - (M/2)*(Ue**2*(np.cos(phi)**4)+U0**2*(np.cos(phi)**2)) + U0*(k+Ue**2*m)*(np.cos(phi)**3)
    
        Ev=-(1/2)*(K+Ue**2*M)*(np.cos(phi)**2)*(np.sin(phi)**2)

        Ep=-Pse*Q*(np.cos(phi)**2)+(Ps0/Rho0)*(M*(1+np.log(Rho0/Rhoe))-C)*(np.cos(phi)**2)
        
        e_th=-cv*E*(np.cos(phi)**2)+cv*Ts0*(M*(1+np.log(Tse/Ts0))+E_prime)*np.cos(phi)**2
        
        A = A = 1008*Ts0*A_prime
        
        list_Eu.append(Eu)
        list_Ev.append(Ev)
        list_Ep.append(Ep)
        list_e_th.append (e_th)
        list_A.append(A)
        
    for i in range(np_up,np_trailing):

        Ue_U0 = -df['Ue/Vinf'][i]
        Me = M0*Ue_U0
        H = df['H'][i]
        Ue = U0*Ue_U0
        theta = df['Theta'][i]
        x = df["x"][i]
        Rhoe = Rho0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (1/(gamma-1))
        Tse = Ts0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) 
        Pse = Ps0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (gamma/(gamma-1)) 

        if x < bot_xtr :
             K,M,k,m,Q,C,E,E_prime,A_prime = ex_param.complete_laminar(H,Me,Ue,Rhoe,Tse,x,Ps0,Pse,M0)

        else :
            K,M,k,m,Q,C,E,E_prime,A_prime = ex_param.complete_turbulent(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0)
            
        phi= lower_sensor_angle[i-np_up]
            
        Eu = -(K/2)*(np.cos(phi)**4) - (M/2)*(Ue**2*(np.cos(phi)**4)+U0**2*(np.cos(phi)**2)) + U0*(k+Ue**2*m)*(np.cos(phi)**3)
                    
        Ev = -(1/2)*(K+Ue**2*M)*(np.cos(phi)**2)*(np.sin(phi)**2)

        Ep = -Pse*Q*(np.cos(phi)**2)+(Ps0/Rho0)*(M*(1+np.log(Rho0/Rhoe))-C)*(np.cos(phi)**2)

        e_th = -cv*E*(np.cos(phi)**2)+cv*Ts0*(M*(1+np.log(Tse/Ts0))+E_prime)*np.cos(phi)**2
        
        A = A = 1008*Ts0*A_prime

        list_Eu.append(Eu)
        list_Ev.append(Ev)
        list_Ep.append(Ep)
        list_e_th.append(e_th)
        list_A.append(A)

    for i in range(np_trailing,l):
                            
        Ue_U0 = df['Ue/Vinf'][i]
        Me = M0*Ue_U0
        H = df['H'][i]
        Ue = U0*Ue_U0
        theta=df['Theta'][i]
        Rhoe = Rho0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (1/(gamma-1))
        Tse = Ts0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) 
        Pse = Ps0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (gamma/(gamma-1)) 
            
        K,M,k,m,Q,C,E,E_prime,A_prime = ex_param.complete_wake(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0)

        phi = 0 

        Eu = -(K/2)*(np.cos(phi)**4) - (M/2)*(Ue**2*(np.cos(phi)**4)+U0**2*(np.cos(phi)**2)) + U0*(k+Ue**2*m)*(np.cos(phi)**3)
            
        Ev = -(1/2)*(K+Ue**2*M)*(np.cos(phi)**2)*(np.sin(phi)**2)
            
        Ep = -Pse*Q*(np.cos(phi)**2)+(Ps0/Rho0)*(M*(1+np.log(Rho0/Rhoe))-C)*(np.cos(phi)**2)
            
        e_th = -cv*E*(np.cos(phi)**2)+cv*Ts0*(M*(1+np.log(Tse/Ts0))+E_prime)*np.cos(phi)**2
        
        A = A = 1008*Ts0*A_prime
                
        list_Eu.append(Eu)
        list_Ev.append(Ev)
        list_Ep.append(Ep)
        list_e_th.append (e_th)
        list_A.append(A)

    array_Eu=np.array(list_Eu)
    array_Ev=np.array(list_Ev)
    array_Ep=np.array(list_Ep)
    array_e_th=np.array(list_e_th)
    array_e_m=array_Eu+array_Ep+array_Ev
    array_A = np.array(list_A)
        
    nd_Eu = array_Eu/((1/2)*Rho0*U0**3)*1E4
    nd_Ev = array_Ev/((1/2)*Rho0*U0**3)*1E4
    nd_Ep = array_Ep/((1/2)*Rho0*U0**3)*1E4
    nd_e_m = array_e_m/((1/2)*Rho0*U0**3)*1E4
    nd_e_th = array_e_th/((1/2)*Rho0*U0**3)*1E4
    nd_A = array_A/((1/2)*Rho0*U0**3)*1E4

    return (nd_Eu,nd_Ev,nd_Ep,nd_e_m,nd_e_th,nd_A),(array_Eu,array_Ev, array_Ep,array_e_m, array_e_th, array_A)


def Xfoil_Turb_Airfoil_Computation(df,upper_sensor_angle,lower_sensor_angle,M0,Rho0,Ps0,cv,gamma,Ts0):
    """
    Takes XFoil BL informations in a fully turbulent BL and output exergy 
    values at each sensor point
    
    Parameters
    ----------
    df : pandas dataframe
        dataframe containing the coordinates and BL property at each point of
        the aerofoil
    upper_sensor_angle : list
        list containing the slope of the airfoil at each point on the upper side
        of the aerofoil
    lower_sensor_angle : list
        list containing the slope of the airfoil at each point on the lower side of the aerofoil
    M0 : float
        Freestream Mach
    Rho0 : float
        Freestream temperature
    Ps0 : float
        Freestream pressure
    cv : float
        specific heat capacity of the fluid
    gamma : float
        specific heat ratio of the fluid
    Ts0 : float
        freestream temperature

    Returns
    -------
    A tuple containing two different tuple :
    the first tuple contains the non-dimensional exergetic value
    and the second the dimensional exergetic values
    As described in Bourreau-Tirel paper those value 
    are arranged in arrays wich  contain respectively : 
        Eu : Axial Exergy
        Ev : Transverse Exergy
        Ep : Pressure Exergy
        e_m : mechanical exergy
        e_th : thermal exergy
        A : anergy
    
    """
    list_Eu = []
    list_Ev = []
    list_Ep = []
    list_e_th = []
    list_A = []
    
    U0 = M0*347
    
    np_up = LE_index_finder(df)
    np_trailing = TE_index_finder(df)
    l=len(df['x'])
    print(np_up)
    for i in range(np_up-1,-1,-1):
        
        Ue_U0 = df['Ue/Vinf'][i]
        Me = M0*Ue_U0
        H = df['H'][i]
        Ue = U0*Ue_U0
        theta = df['Theta'][i]
        Rhoe = Rho0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (1/(gamma-1))
        Tse = Ts0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) 
        Pse = Ps0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (gamma/(gamma-1)) 

        K,M,k,m,Q,C,E,E_prime,A_prime = ex_param.complete_turbulent(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0)

        phi = upper_sensor_angle[i]
                
        Eu = -(K/2)*(np.cos(phi)**4) - (M/2)*(Ue**2*(np.cos(phi)**4)+U0**2*(np.cos(phi)**2)) + U0*(k+Ue**2*m)*(np.cos(phi)**3)
    
        Ev = -(1/2)*(K+Ue**2*M)*(np.cos(phi)**2)*(np.sin(phi)**2)

        Ep = -Pse*Q*(np.cos(phi)**2)+(Ps0/Rho0)*(M*(1+np.log(Rho0/Rhoe))-C)*(np.cos(phi)**2)
        
        e_th = -cv*E*(np.cos(phi)**2)+cv*Ts0*(M*(1+np.log(Tse/Ts0))+E_prime)*np.cos(phi)**2
        
        A = 1008*Ts0*A_prime
        
        list_Eu.append(Eu)
        list_Ev.append(Ev)
        list_Ep.append(Ep)
        list_e_th.append (e_th)
        list_A.append (A)
        
    for i in range(np_up,np_trailing):

        Ue_U0 = -df['Ue/Vinf'][i]
        Me = M0*Ue_U0
        H = df['H'][i]
        Ue = U0*Ue_U0
        theta = df['Theta'][i]
        Rhoe = Rho0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (1/(gamma-1))
        Tse = Ts0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) 
        Pse = Ps0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (gamma/(gamma-1)) 
        
        K,M,k,m,Q,C,E,E_prime,A_prime = ex_param.complete_turbulent(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0)

        phi= lower_sensor_angle[i-np_up]
        
        Eu = -(K/2)*(np.cos(phi)**4) - (M/2)*(Ue**2*(np.cos(phi)**4)+U0**2*(np.cos(phi)**2)) + U0*(k+Ue**2*m)*(np.cos(phi)**3)
                
        Ev = -(1/2)*(K+Ue**2*M)*(np.cos(phi)**2)*(np.sin(phi)**2)

        Ep = -Pse*Q*(np.cos(phi)**2)+(Ps0/Rho0)*(M*(1+np.log(Rho0/Rhoe))-C)*(np.cos(phi)**2)
            
        e_th = -cv*E*(np.cos(phi)**2)+cv*Ts0*(M*(1+np.log(Tse/Ts0))+E_prime)*np.cos(phi)**2
            
        A = 1008*Ts0*A_prime
            
        list_Eu.append(Eu)
        list_Ev.append(Ev)
        list_Ep.append(Ep)
        list_e_th.append(e_th)
        list_A.append(A)
    
    for i in range(np_trailing,l):
                        
        Ue_U0 = df['Ue/Vinf'][i]
        Me = M0*Ue_U0
        H = df['H'][i]
        Ue = U0*Ue_U0
        theta=df['Theta'][i]
        Rhoe = Rho0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (1/(gamma-1))
        Tse = Ts0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) 
        Pse = Ps0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (gamma/(gamma-1)) 
        
        K,M,k,m,Q,C,E,E_prime,A_prime = ex_param.complete_wake(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0)

        phi=0 

        Eu = -(K/2)*(np.cos(phi)**4) - (M/2)*(Ue**2*(np.cos(phi)**4)+U0**2*(np.cos(phi)**2)) + U0*(k+Ue**2*m)*(np.cos(phi)**3)
        
        Ev = -(1/2)*(K+Ue**2*M)*(np.cos(phi)**2)*(np.sin(phi)**2)
        
        Ep = -Pse*Q*(np.cos(phi)**2)+(Ps0/Rho0)*(M*(1+np.log(Rho0/Rhoe))-C)*(np.cos(phi)**2)
        
        e_th = -cv*E*(np.cos(phi)**2)+cv*Ts0*(M*(1+np.log(Tse/Ts0))+E_prime)*np.cos(phi)**2
            
        A = 1008*Ts0*A_prime
            
        list_Eu.append(Eu)
        list_Ev.append(Ev)
        list_Ep.append(Ep)
        list_e_th.append(e_th)
        list_A.append(A)
        
    array_Eu = np.array(list_Eu)
    array_Ev = np.array(list_Ev)
    array_Ep = np.array(list_Ep)
    array_e_m = array_Eu+array_Ep+array_Ev
    array_e_th = np.array(list_e_th)
    array_A = np.array(list_A)
    
    nd_Eu = array_Eu/((1/2)*Rho0*(U0**3))*1E4
    nd_Ev = array_Ev/((1/2)*Rho0*(U0**3))*1E4
    nd_Ep = array_Ep/((1/2)*Rho0*(U0**3))*1E4
    nd_e_m = array_e_m/((1/2)*Rho0*(U0**3))*1E4
    nd_e_th = array_e_th/((1/2)*Rho0*(U0**3))*1E4
    nd_A = array_A/((1/2)*Rho0*(U0**3))*1E4
                
    return (nd_Eu,nd_Ev,nd_Ep,nd_e_m,nd_e_th,nd_A),(array_Eu,array_Ev, array_Ep,array_e_m, array_e_th,array_A)
