# -*- coding: utf-8 -*-
"""
@author: Pierre Hanappe
This package contain the functions that solve for the exergy parameter in neuralfoil
"""

import numpy as np
import Exergy_Params as ex_param

#%% Parsing neuralfoil geometry and aerodynamics data

def analyze_dictionary(aero):
    """
    Group the values of the 32 upper or lower BL sensor of neuralfoil by category (theta, H...)
    Parameters
    ----------
    aero : dict
        output of get_aero_from_neuralfoil function

    Returns
    -------
    grouped : dict
        Dictionary similar to aero with the 32 values of each BL category grouped 
        in an array with the BL category as key
        
    """
    grouped = {}
    for key, values in aero.items():
        parts = key.rsplit("_", 1)
        if len(parts)>1 and parts[1].isdigit():
            prefix = parts[0]
        else:
            prefix = key  # fallback if it doesn't match the expected pattern
        if prefix not in grouped:
            grouped[prefix] = []
        grouped[prefix].append(values)
    return grouped


def get_angle_from_geometry(airfoil):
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
    np_up = airfoil.LE_index()
    coords = airfoil.coordinates
    x, y = coords[:, 0], coords[:, 1]    
    dydx = np.gradient(y, x)  
    phi = np.arctan(dydx)
    phi_up = phi[:np_up]
    phi_down = phi[np_up:]
    return phi_up, phi_down


def index_finder(airfoil):
    """
    finds the nearest points of an airfoil geometry to each NeuralFoil's BL sensor and 
    returns their index

    Parameters
    ----------
    airfoil : Aerosandbox's Airfoil objects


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
    np_up=airfoil.LE_index()
    upper_x_coordinates=airfoil.coordinates[:np_up,0]
    lower_x_coordinates=airfoil.coordinates[np_up:,0]
    for i in range(32):
        up_x=np.argmin(np.abs(upper_x_coordinates - i/32))
        upper_index.append(up_x)
        low_x=np.argmin(np.abs(lower_x_coordinates -i/32))
        lower_index.append(low_x)
    return upper_index,lower_index


def sensor_angle(angle,index):
    """
    Gives the slope of the airfoil at each sensor position    

    Parameters
    ----------
    angle : tuple
        tuple containing two arrays, one for the slope at each coordinates 
        describing an arfoil on the upper side and one for the slope 
        on the lower side, in radians
    index : tuple
        tuple containing two arrays, one for the index of the closest coordinates 
        describing an arfoil to a BL sensor on the upper side and one for 
        their index on the lower side.

    Returns
    -------
    upper_sensor_angle : list
        list containing the slope of the airfoil at each 32 BL sensor on the 
        upper side
        
    lower_sensor_angle : list
        list containing the slope of the airfoil at each 32 BL sensor on the 
        lower side

    """
    upper_sensor_angle = []
    lower_sensor_angle = []
    for i in index[0]:
        upper_sensor_angle.append(angle[0][i])
    for i in index[1]:    
        lower_sensor_angle.append(angle[1][i])
    return upper_sensor_angle, lower_sensor_angle

#%% Exergy computation function

def Transitional_Airfoil_Computation(aero_dict,upper_sensor_angle,lower_sensor_angle,M0,Rho0,Ps0,cv,gamma,Ts0):
    """
    Takes NeuralFoil BL informations in a transitional BL and output exergy 
    values at each sensor point
    
    Parameters
    ----------
    aero_dict : dict
        Dictionary similar to the one outputted by 
        get aero_from_neuralfoil with the 32 values of each 
        BL category grouped in an array with the BL category as key
    upper_sensor_angle : list
        list containing the slope of the airfoil at each 32 BL sensor on the 
        upper side
    lower_sensor_angle : list
        list containing the slope of the airfoil at each 32 BL sensor on the 
        lower side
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
    Top_Xtr = aero_dict['Top_Xtr'][0]
    Bot_Xtr = aero_dict['Bot_Xtr'][0]
    
    for i in range(32):
        
        U0 = M0*347
        Ue_U0 = aero_dict['upper_bl_ue/vinf'][i][0]
        H = aero_dict['upper_bl_H'][i][0]
        Ue = U0*Ue_U0
        Me = M0*Ue_U0
        theta = aero_dict['upper_bl_theta'][i][0]
        x = i/32
        Rhoe = Rho0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (1/(gamma-1))
        Tse = Ts0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) 
        Pse = Ps0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (gamma/(gamma-1)) 
        
        if x<Top_Xtr[0] :
            K,M,k,m,Q,C,E,E_prime,A_prime = ex_param.complete_laminar(H,Me,Ue,Rhoe,Tse,x,Ps0,Pse,M0)
        else :
            K,M,k,m,Q,C,E,E_prime,A_prime = ex_param.complete_turbulent(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0)
 
        phi = upper_sensor_angle[i]
                
        Eu = -(M/2)*((U0**2)*(np.cos(phi)**2))-(M/2)*((Ue**2)*(np.cos(phi)**4))-(K/2)*(np.cos(phi)**4)+ U0*(k+(Ue**2)*m)*(np.cos(phi)**3)
        
        Ev = -(1/2)*(K+Ue**2*M)*(np.cos(phi)**2)*(np.sin(phi)**2)

        Ep = -Pse*Q*(np.cos(phi)**2)+(Ps0/Rho0)*(M*(1+np.log(Rho0/Rhoe))-C)*(np.cos(phi)**2)
        
        e_th = -cv*E*(np.cos(phi)**2)+cv*Ts0*(M*(1+np.log(Tse/Ts0))+E_prime)*np.cos(phi)**2
        
        A = 1008*Ts0*A_prime
        
        list_Eu.append(Eu)
        list_Ev.append(Ev)
        list_Ep.append(Ep)
        list_e_th.append (e_th)
        list_A.append(A)
        
    for i in range(32):
            
        U0 = M0*347
        Ue_U0 = - aero_dict['lower_bl_ue/vinf'][i][0]
        H = aero_dict['lower_bl_H'][i][0]
        Ue = U0*Ue_U0
        Me = M0*Ue_U0
        theta = aero_dict['lower_bl_theta'][i][0]
        x = i/32
        Rhoe = Rho0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (1/(gamma-1))
        Tse = Ts0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) 
        Pse = Ps0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (gamma/(gamma-1)) 

        
        if x<Bot_Xtr[0] :
            K,M,k,m,Q,C,E,E_prime,A_prime = ex_param.complete_laminar(H,Me,Ue,Rhoe,Tse,x,Ps0,Pse,M0)
        else :
            K,M,k,m,Q,C,E,E_prime,A_prime = ex_param.complete_turbulent(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0)

        phi = upper_sensor_angle[i]
                    
        Eu = -(M/2)*((U0**2)*(np.cos(phi)**2))-(M/2)*((Ue**2)*(np.cos(phi)**4))-(K/2)*(np.cos(phi)**4)+ U0*(k+(Ue**2)*m)*(np.cos(phi)**3)

        Ev = -(1/2)*(K+Ue**2*M)*(np.cos(phi)**2)*(np.sin(phi)**2)

        Ep = -Pse*Q*(np.cos(phi)**2)+(Ps0/Rho0)*(M*(1+np.log(Rho0/Rhoe))-C)*(np.cos(phi)**2)
            
        e_th = -cv*E*(np.cos(phi)**2)+cv*Ts0*(M*(1+np.log(Tse/Ts0))+E_prime)*np.cos(phi)**2
            
        A = 1008*Ts0*A_prime
            
        list_Eu.append(Eu)
        list_Ev.append(Ev)
        list_Ep.append(Ep)
        list_e_th.append (e_th)
        list_A.append(A)
        
    array_Eu = np.array(list_Eu)
    array_Ev = np.array(list_Ev)
    array_Ep = np.array(list_Ep)
    array_e_m = array_Eu+array_Ep+array_Ev
    array_e_th = np.array(list_e_th)
    array_A = np.array(list_A)
        
    nd_Eu = array_Eu/((1/2)*Rho0*U0**3)*1E4
    nd_Ev = array_Ev/((1/2)*Rho0*U0**3)*1E4
    nd_Ep = array_Ep/((1/2)*Rho0*U0**3)*1E4
    nd_e_m = array_e_m/((1/2)*Rho0*U0**3)*1E4
    nd_e_th = array_e_th/((1/2)*Rho0*U0**3)*1E4
    nd_A = array_A/((1/2)*Rho0*U0**3)*1E4
         
    return (nd_Eu,nd_Ev,nd_Ep,nd_e_m,nd_e_th,nd_A),(array_Eu,array_Ev, array_Ep,array_e_m, array_e_th,array_A)


def Turb_Airfoil_Computation(aero_dict,upper_sensor_angle,lower_sensor_angle,M0,Rho0,Ps0,cv,gamma,Ts0):
    """
    Takes NeuralFoil BL informations in a fully turbulent BL and output exergy 
    values at each sensor point
    
    Parameters
    ----------
    aero_dict : dict
        Dictionary similar to the one outputted by 
        get aero_from_neuralfoil with the 32 values of each 
        BL category grouped in an array with the BL category as key
    upper_sensor_angle : list
        list containing the slope of the airfoil at each 32 BL sensor on the 
        upper side
    lower_sensor_angle : list
        list containing the slope of the airfoil at each 32 BL sensor on the 
        lower side
    M0 : float
        Freestream Mach
    Rho0 : float
        Freestream temperature
    Ps0 : float
        Freestream pressure
    cv : float
        specific heat capacity of the gas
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
    
    for i in range(32):
                
        
        Ue_U0 = aero_dict['upper_bl_ue/vinf'][i][0]
        H = aero_dict['upper_bl_H'][i][0]
        Ue=U0*Ue_U0
        Me=M0*Ue_U0
        theta=aero_dict['upper_bl_theta'][i][0]
        Rhoe = Rho0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (1/(gamma-1))
        Tse = Ts0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) 
        Pse = Ps0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (gamma/(gamma-1)) 
        

        K,M,k,m,Q,C,E,E_prime,A_Prime = ex_param.complete_turbulent(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0)

        phi = upper_sensor_angle[i]
                
        Eu = -(K/2)*(np.cos(phi)**4) - (M/2)*(Ue**2*(np.cos(phi)**4)+U0**2*(np.cos(phi)**2)) + U0*(k+Ue**2*m)*(np.cos(phi)**3)
        
        #-(M/2)*((U0**2)*(np.cos(phi)**2))-(M/2)*((Ue**2)*(np.cos(phi)**4))-(K/2)*(np.cos(phi)**4)+ U0*(k+(Ue**2)*m)*(np.cos(phi)**3)
        
        Ev = -(1/2)*(K+Ue**2*M)*(np.cos(phi)**2)*(np.sin(phi)**2)

        Ep = -Pse*Q*(np.cos(phi)**2)+(Ps0/Rho0)*(M*(1+np.log(Rho0/Rhoe))-C)*(np.cos(phi)**2)
        
        e_th = -cv*E*(np.cos(phi)**2)+cv*Ts0*(M*(1+np.log(Tse/Ts0))+E_prime)*np.cos(phi)**2
        
        A = 1008*Ts0*A_Prime
        
        list_Eu.append(Eu)
        list_Ev.append(Ev)
        list_Ep.append(Ep)
        list_e_th.append (e_th)
        list_A.append(A)
        
    for i in range(32):

        Ue_U0 = - aero_dict['lower_bl_ue/vinf'][i][0]
        H = aero_dict['lower_bl_H'][i][0]
        Ue = U0*Ue_U0
        Me = M0*Ue_U0
        theta = aero_dict['lower_bl_theta'][i][0]
        Rhoe = Rho0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (1/(gamma-1))
        Tse = Ts0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) 
        Pse = Ps0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (gamma/(gamma-1)) 

        K,M,k,m,Q,C,E,E_prime,A_Prime = ex_param.complete_turbulent(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0)

        phi = lower_sensor_angle[i]

        Eu = -(K/2)*(np.cos(phi)**4) - (M/2)*(Ue**2*(np.cos(phi)**4)+U0**2*(np.cos(phi)**2)) + U0*(k+Ue**2*m)*(np.cos(phi)**3)    
        #-(M/2)*((U0**2)*(np.cos(phi)**2))-(M/2)*((Ue**2)*(np.cos(phi)**4))-(K/2)*(np.cos(phi)**4)+ U0*(k+(Ue**2)*m)*(np.cos(phi)**3)

        Ev = -(1/2)*(K+Ue**2*M)*(np.cos(phi)**2)*(np.sin(phi)**2)

        Ep = -Pse*Q*(np.cos(phi)**2)+(Ps0/Rho0)*(M*(1+np.log(Rho0/Rhoe))-C)*(np.cos(phi)**2)
            
        e_th = -cv*E*(np.cos(phi)**2)+cv*Ts0*(M*(1+np.log(Tse/Ts0))+E_prime)*np.cos(phi)**2
            
        A = 1008*Ts0*A_Prime*np.cos(phi)**2
            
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
        
    nd_Eu = array_Eu/((1/2)*Rho0*U0**3)*1E4
    nd_Ev = array_Ev/((1/2)*Rho0*U0**3)*1E4
    nd_Ep = array_Ep/((1/2)*Rho0*U0**3)*1E4
    nd_e_m = array_e_m/((1/2)*Rho0*U0**3)*1E4
    nd_e_th = array_e_th/((1/2)*Rho0*U0**3)*1E4
    nd_A = array_A/((1/2)*Rho0*U0**3)*1E4
        
    return (nd_Eu,nd_Ev,nd_Ep,nd_e_m,nd_e_th,nd_A),(array_Eu,array_Ev, array_Ep,array_e_m, array_e_th,array_A)


def fast_anergy_computation(aero_dict,upper_sensor_angle,lower_sensor_angle,M0,Rho0,Ps0,cv,gamma,Ts0):
    """
    Takes NeuralFoil BL informations and output the non-dimensional anergy at each sensor point
    Parameters
    ----------
    aero_dict : dict
        Dictionary similar to the one outputted by 
        get aero_from_neuralfoil with the 32 values of each 
        BL category grouped in an array with the BL category as key
    upper_sensor_angle : list
        list containing the slope of the airfoil at each 32 BL sensor on the 
        upper side
    lower_sensor_angle : list
        list containing the slope of the airfoil at each 32 BL sensor on the 
        lower side
    M0 : float
        Freestream Mach
    Rho0 : float
        Freestream temperature
    Ps0 : float
        Freestream pressure
    cv : float
        specific heat capacity of the gas
    gamma : float
        specific heat ratio of the fluid
    Ts0 : float
        freestream temperature

    Returns
    -------
    A : float
        non-dimensional anergy
    """
    A = 0
    U0 = M0*347
    
    Ue_U0 = aero_dict['upper_bl_ue/vinf'][29][0]
    H = aero_dict['upper_bl_H'][29][0]
    Ue=U0*Ue_U0
    Me=M0*Ue_U0
    theta=aero_dict['upper_bl_theta'][29][0]
    Rhoe = Rho0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (1/(gamma-1))
    Tse = Ts0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) 
    Pse = Ps0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (gamma/(gamma-1)) 
        
    K,M,k,m,Q,C,E,E_prime,A_Prime = ex_param.complete_turbulent(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0)

    phi = upper_sensor_angle[29]
                
    A = 1008*Ts0*A_Prime*np.cos(phi)**2    
        
    Ue_U0 = - aero_dict['lower_bl_ue/vinf'][29][0]
    H = aero_dict['lower_bl_H'][29][0]
    Ue = U0*Ue_U0
    Me = M0*Ue_U0
    theta = aero_dict['lower_bl_theta'][29][0]
    Rhoe = Rho0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (1/(gamma-1))
    Tse = Ts0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) 
    Pse = Ps0 * ((2+(gamma-1)*(M0**2)) / (2+(gamma-1)*(Ue_U0*M0)**2)) ** (gamma/(gamma-1)) 

    K,M,k,m,Q,C,E,E_prime,A_Prime = ex_param.complete_turbulent(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0)

    phi = lower_sensor_angle[29]
            
    A = A + 1008*Ts0*A_Prime*np.cos(phi)**2
                    
    nd_A = A/((1/2)*Rho0*U0**3)*1E4
        
    return nd_A
