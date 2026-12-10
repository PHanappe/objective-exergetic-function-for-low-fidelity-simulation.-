# -*- coding: utf-8 -*-
"""

@author: Pierre Hanappe

This package contains all the function nescessary to compute exergy values
given boundary layer properties at a certain point on the airfoil

For further understanding see https://doi.org/10.2514/1.J066005
"""
import aerosandbox.numpy as np
import falkner_skan as fs
import turbulent_solver as turb

#%% Functions computing key parameter needed for proper exergy evaluations (notably compressibility effects)


def Hk(H, Me) :
    Hk = (H-0.29*(Me**2))/(1+0.113*Me**2)
    return Hk

def Beta(Hk) :
    Beta = 1/(4.74*Hk-9.82)+0.078*np.tanh(Hk-2.73)-0.39
    return Beta

def Theta_K(theta,hk,Me):
    theta_k = theta/(1-(0.92*(Me**2)/(7.09+Me**2))*np.tanh(1.49*hk-0.9))
    return theta_k

def enthalpy_factor(U,Ue,Pr,Me):
    return 1 + np.sqrt(Pr)*((1.4-1)/2)*(Me**2)*(1-(U/Ue)**2)

def wake_region(Ue,n,hk,Theta_K):
    delta_u=((4/3)*(hk-1)/hk)*Ue
    little_delta = 3*Theta_K*hk**2 / ( 2*(hk-1) )
    U=Ue-delta_u*((1+np.cos(np.pi*n/little_delta))/2 )
    return U,little_delta

def laminar_region(H,Me):
    hk=Hk(H,Me)
    betak=Beta(hk)
    m=betak/(2-betak)
    sol=fs.falkner_skan(m)
    return sol,hk,betak
    
#%% Actual compute of the Exergy analysis parameter given laminar, turbulent or wake condition

def complete_laminar(H,Me,Ue,Rhoe,Tse,x,Ps0,Pse,M0):
    """
    Takes the BL properties given by NeuralFoil and XFoil and output all the
    integral BL quantities nescessary for exergy analysis in the laminar regime
    See : https://doi.org/10.2514/1.J066005
    
    Parameters
    ----------

    H : float
        Shape factor of the boundary layer
    Me : float
        Mach at the edge of the boundary layer
    Rhoe : float
        density at the edge of the boundary layer
    Ts0 : float
        temperature at the edge of the boundary layer
    Ps0 : float
        Freestream pressure
    Pse : float
        specific heat capacity of the fluid
    M0 : float
        freestream Mach

    
    Returns
    -------
    K : float
        Integral boundary layer kinetic energy flux
    M : float
        Integral boundary layer kinetic mass flux
    k : float
        Integral boundary layer defect kinetic energy
    m : float
        Integral boundary layer defect density
    Q : float
        Velocity thickness
    C : float
        Density logarithm-thickness
    E : float
        Thermal integral defecttemperature
    E_prime : float
        Thermal logarithm-flux defect
    A_prime : float
        Anergy

    """
    sol,hk,m=laminar_region(H, Me)
    eta,f1,f2,f3=sol
    index=np.searchsorted(f1, 0.99)
    factor=enthalpy_factor(f1, 1, 0.7, Me)
    
    U0 = M0*348
    
    theta_star = np.trapezoid(
        (1-f1[:index]**2)*f1[:index]/factor[:index],
        dx=eta[1]
    ) * np.sqrt(2 / (m + 1))
    
    delta_star = np.trapezoid(
        1-f1[:index]/factor[:index],
        dx=eta[1]
    ) * np.sqrt(2 / (m + 1))
        
    theta_prime_star = np.trapezoid(
        (1-f1[:index]**2)/factor[:index],
        dx=eta[1]
    ) * np.sqrt(2 / (m + 1))
    
    delta_prime_star = np.trapezoid(
        1-1/factor[:index],
        dx=eta[1]
    ) * np.sqrt(2 / (m + 1))

    delta_v = np.trapezoid(
        1-f1[:index],
        dx=eta[1]
    ) * np.sqrt(2 / (m + 1))

    delta_c = np.trapezoid(
        np.log(factor[:index])*f1[:index]/factor[:index],
        dx=eta[1]
    ) * np.sqrt(2 / (m + 1))

    delta_e = np.trapezoid(
        1-f1[:index],
        dx=eta[1]
    ) * np.sqrt(2 / (m + 1))

    delta_e_prime = np.trapezoid(
        -np.log(factor[:index])*f1[:index]/factor[:index],
        dx=eta[1]
    ) * np.sqrt(2 / (m + 1))
    
    A_prime= np.trapezoid((Rhoe/factor[:index])*f1[:index]*Ue*np.log(
        ((Pse/Ps0)**(-0.4/1.4))*(1+(0.4/2)*(M0**2)*(1-(f1[:index]*Ue/U0)**2))),
        dx=eta[1]
    ) * np.sqrt(2 / (m + 1))
    
    nu = 0.000015
    dFs = np.sqrt(nu*x/(Ue))
    
    K = Rhoe*(Ue**3)*theta_star*dFs
    M = Rhoe*Ue*delta_star*dFs
    k = Rhoe*(Ue**2)*theta_prime_star*dFs
    m = Rhoe*delta_prime_star*dFs
    Q = Ue*delta_v*dFs
    C = Rhoe*Ue*delta_c*dFs
    E = Rhoe*Tse*Ue*delta_e*dFs
    E_prime = Rhoe*Ue*delta_e_prime*dFs

    return K,M,k,m,Q,C,E,E_prime,A_prime

def complete_turbulent(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0):
    """
    Takes the BL properties given by NeuralFoil and XFoil and output all the
    integral BL quantities nescessary for exergy analysis in the turbulent  regime
    See : https://doi.org/10.2514/1.J066005

    Parameters
    ----------

    H : float
        Shape factor of the boundary layer
        Me : float
        Mach at the edge of the boundary layer
        Rhoe : float
        density at the edge of the boundary layer
        Ts0 : float
        temperature at the edge of the boundary layer
        Ps0 : float
        Freestream pressure
        Pse : float
        specific heat capacity of the fluid
        M0 : float
        freestream Mach


    Returns
    -------
    K : float
        Integral boundary layer kinetic energy flux
    M : float
        Integral boundary layer kinetic mass flux
    k : float
        Integral boundary layer defect kinetic energy
    m : float
        Integral boundary layer defect density
    Q : float
        Velocity thickness
    C : float
        Density logarithm-thickness
    E : float
        Thermal integral defecttemperature
    E_prime : float
        Thermal logarithm-flux defect
    A_prime : float
        Anergy

"""
    Y = np.linspace(0, 40,4000)
    hk = Hk(H, Me)
    theta_k = Theta_K(theta,hk, Me)
    Re = Ue*theta_k/0.000015

    f1 = turb.Up(Re, hk, Y, 1)[0]/turb.Up(Re, hk, Y, 1)[1]
    index = np.searchsorted(f1, 0.99)
    factor = enthalpy_factor(f1, 1, 0.85, Me)
    
    U0 = M0*348
    
    theta_star = np.trapezoid(
        (1-f1[:index]**2)*f1[:index]/factor[:index],
        dx=theta_k*Y[1])
    
    delta_star = np.trapezoid(
        1-f1[:index]/factor[:index],
        dx=theta_k*Y[1])
    
    theta_prime_star = np.trapezoid(
        (1-f1[:index]**2)/factor[:index],
        dx=theta_k*Y[1])

    delta_prime_star = np.trapezoid(
        1-1/factor[:index],
        dx=theta_k*Y[1])

    delta_v = np.trapezoid(
        1-f1[:index],
        dx=theta_k*Y[1])

    delta_c = np.trapezoid(
        np.log(factor[:index])*f1[:index]/factor[:index],
        dx=theta_k*Y[1])

    delta_e = np.trapezoid(
        1-f1[:index],
        dx=theta_k*Y[1])

    delta_e_prime = np.trapezoid(
        -np.log(factor[:index])*f1[:index]/factor[:index],
        dx=theta_k*Y[1])
    
    A_prime= np.trapezoid((Rhoe/factor[:index])*f1[:index]*Ue*np.log(
        ((Pse/Ps0)**(-0.4/1.4))*(1+(0.4/2)*(M0**2)*(1-(f1[:index]*Ue/U0)**2))),
        dx=theta_k*Y[1])
    
    K = Rhoe*(Ue**3)*theta_star
    M = Rhoe*Ue*delta_star
    k = Rhoe*(Ue**2)*theta_prime_star
    m = Rhoe*delta_prime_star
    Q = Ue*delta_v
    C = Rhoe*Ue*delta_c
    E = Rhoe*Tse*Ue*delta_e
    E_prime = Rhoe*Ue*delta_e_prime
    
    
    return K,M,k,m,Q,C,E,E_prime,A_prime

def complete_wake(H,Me,Ue,Rhoe,Tse,theta,Ps0,Pse,M0):
    """
    Takes the BL properties given by NeuralFoil and XFoil and output all the
    integral BL quantities nescessary for exergy analysis in the wake
    See : https://doi.org/10.2514/1.J066005
    
    Parameters
    ----------

    H : float
        Shape factor of the boundary layer
    Me : float
        Mach at the edge of the boundary layer
    Rhoe : float
        density at the edge of the boundary layer
    Ts0 : float
        temperature at the edge of the boundary layer
    Ps0 : float
        Freestream pressure
    Pse : float
        specific heat capacity of the fluid
    M0 : float
        freestream Mach

    
    Returns
    -------
    K : float
        Integral boundary layer kinetic energy flux
    M : float
        Integral boundary layer kinetic mass flux
    k : float
        Integral boundary layer defect kinetic energy
    m : float
        Integral boundary layer defect density
    Q : float
        Velocity thickness
    C : float
        Density logarithm-thickness
    E : float
        Thermal integral defecttemperature
    E_prime : float
        Thermal logarithm-flux defect
    A_prime : float
        Anergy

    """
    Y=np.linspace(0, 40*theta,4000)
    hk=Hk(H, Me)
    theta_k=Theta_K(theta,hk, Me)
    f1=[]
    for i in Y :
        result_wake=wake_region(Ue, i, hk, theta_k)
        f1.append(result_wake[0]/Ue)
    f1 = np.array(f1)
    index = np.searchsorted(Y, result_wake[1])
    factor = enthalpy_factor(f1, 1, 0.85, Me)

    
    U0=M0*348
    
    theta_star = np.trapezoid(
        (1-f1[:index]**2)*f1[:index]/factor[:index],
        dx=Y[1])
    
    delta_star = np.trapezoid(
        1-f1[:index]/factor[:index],
        dx=Y[1])
    
    theta_prime_star = np.trapezoid(
        (1-f1[:index]**2)/factor[:index],
        dx=Y[1])

    delta_prime_star = np.trapezoid(
        1-1/factor[:index],
        dx=Y[1])

    delta_v = np.trapezoid(
        1-f1[:index],
        dx=Y[1])

    delta_c = np.trapezoid(
        np.log(factor[:index])*f1[:index]/factor[:index],
        dx=Y[1])

    delta_e = np.trapezoid(
        1-f1[:index],
        dx=Y[1])

    delta_e_prime = np.trapezoid(
        -np.log(factor[:index])*f1[:index]/factor[:index],
        dx=Y[1])
    
    A_prime= np.trapezoid((Rhoe/factor[:index])*f1[:index]*Ue*np.log(
        ((Pse/Ps0)**(-0.4/1.4))*(1+(0.4/2)*(M0**2)*(1-(f1[:index]*Ue/U0)**2))),
        dx=Y[1])
    
    K = Rhoe*(Ue**3)*theta_star
    M = Rhoe*Ue*delta_star
    k = Rhoe*(Ue**2)*theta_prime_star
    m = Rhoe*delta_prime_star
    Q = Ue*delta_v
    C = Rhoe*Ue*delta_c
    E = Rhoe*Tse*Ue*delta_e
    E_prime = Rhoe*Ue*delta_e_prime
    
    
    return K,M,k,m,Q,C,E,E_prime,A_prime
    
