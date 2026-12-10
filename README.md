Here you will find the code I wrote and used during my internship on designing objective

function for exergy optimisation. See the internship report for further information





How to navigate the folder 

From the highest level program to the lowest :







**implementation\_optimisation.py** is the main file that was used to generate the figures 

related to defect exergy in the boundary layer using NeuralFoil and XFoil



**effect\_of\_alpha.py** is aimed to study the discrepancy between NeuralFoil and XFoil predicted 

shape factor



**mdo\_PER.py**, written by Anna Schuller and slightly adapted to my code, is used to run an optimisation between the lift coefficient and a surrogate for the PER







**Complete\_Solver.py** and **XFoil\_Complete\_Solver.py** contain all the function needed to compute

exergy value in the boundary layer along the full length of the aerofoil using NeuralFoil 

and XFoil data respectively



**Exergy\_Params.py** contain all the function needed to compute exergy value at a specific point

along the chord of the aerofoil







**falkner\_skan.py**, written by Peter Sharpe allows to resolve the Velocity profile in the laminar regime using the Falkner-Skan solution



**turbulent\_solver.py** resolves the Velocity profile in the turbulent boundary layer using 

the semi-empirical Swafford method







**Paper\_figures** is a folder containing all the figure from Bourreau-Tirel paper used to be 

compared with the result of this code



**XFoil\_naca0012\_turbulent** contains XFoil boundary layer data for a fully turbulent boundary layer at different alpha



**XFoil\_naca0012\_transitional** contains XFoil boundary layer data for a transitional boundary layer at different alpha



**XFoil\_dae11** contains XFoil boundary layer data for dae11 aerofoil and transitional boundary

layer at different alpha













&#x20;





