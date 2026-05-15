# Synthetic Models Repository

**Author:** Manlio De Domenico  
**Last update:** 11 Aug 2019  
**Description:** Simulated network models, collective dynamics models and correlation analyses

-- 

## Terminology

* `NETMODEL`: 
	* **BA**: Barabasi-Albert (scale free)
	* **ER**: Erdos-Renyi (uniformly random)
	* **L**: Lattice
	* **LFR**: Lancichinetti-Fortunato-Radicchi (community + scale-free) 
	* **HSBM4**: Hierarchical Stochastic Block Model (community)
	* **RGG**: Random Geometric Graph
	* **SF2**: Configuration Model (scale free)
	* **SBM4**: Stochastic Block Model (community)
	* **WS**: Watts-Strogatz (small-world)
* `DYNMODEL`: 
	* **ARMA**: Auto-Regressive Moving Average (linear)
	* **LOGISTIC**: Population dynamics, R. May 1976 (nonlinear)
	* **LORENZ**: Chaotic Attractor (nonlinear)
* `METHOD`: 
	* **CC**: zero-lag cross-correlation 
	* **SC**: Spearman's rank correlation 
	* **SpeCoh**: spectral coherence 
	* **TE**: transfer entropy 
	* **MI**: mutual information 
	* **CCM**: convergent cross-mapping


## Folder structure

- `TOY`: root folder
	-  Network models `NETMODEL` with size $$N$$ has its own folder (eg, `BA_N256`)
		- Here there are edges lists (eg, `BA_r1.edges`). Multiple realizations available.
		- `Dynamics`: folder for collective dynamics
			- Dynamic models corresponding to different `DYNMODEL` (eg, `ARMA`, `LOGISTIC`, `LORENZ`)
				- Collective dynamics files (`multits`) in rds format
				- Correlation $$N\times N$$ matrices in rds format corresponding to different methods (`METHOD`)

Summary:

`TOY > NETMODEL_N256 > *.edges`
`TOY > NETMODEL_N256 > Dynamics > DYNMODEL > *_multits.rds`
`TOY > NETMODEL_N256 > Dynamics > DYNMODEL > *_corrmat_METHOD.rds`

## Network files filename format

The filename of each network is:

`NETMODEL_rX.edges`

where:

* `X` [1-100]: integer ID corresponding to the random realization of the network model. The edges list is in `NETMODEL_rX.edges`


## Time series files filename format

The filename of each multivariate time series is:

`NETMODEL_rX_DYNMODEL_rY_multits.rds`

where:

* `X` [1-100]: integer ID corresponding to the random realization of the network model. The edges list is in `NETMODEL_rX.edges`
* `Y` [1-100]: integer ID corresponding to the random realization of the collective dynamics

## Correlation files filename format

The filename of each correlation matrix is:

`NETMODEL_rX_DYNMODEL_rY_surrZ_corrmat_METHOD.rds`

where:

* `X` [1-100]: integer ID corresponding to the random realization of the network model. The edges list is in `NETMODEL_rX.edges`
* `Y` [1-100]: integer ID corresponding to the random realization of the collective dynamics
* `Z` [1-100]: integer ID corresponding to the random surrogate of the collective dynamics

## License

## Copyright and license

For the moment, this software is under the

**Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0) License**

You are free to:

* **Share** — copy and redistribute the material in any medium or format

*The licensor cannot revoke these freedoms as long as you follow the license terms.*

Under the following terms:

* **Attribution** — You must give appropriate credit, provide a link to the license, and indicate if changes were made. You may do so in any reasonable manner, but not in any way that suggests the licensor endorses you or your use.

* **NonCommercial** — You may not use the material for commercial purposes.

* **NoDerivatives** — If you remix, transform, or build upon the material, you may not distribute the modified material.

* **No additional restrictions** — You may not apply legal terms or technological measures that legally restrict others from doing anything the license permits.

--
You can find a full copy of the license at this [link](https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode)