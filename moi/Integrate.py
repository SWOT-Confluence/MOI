# Standard imports
import warnings
import sys
import datetime
import copy

# Third-party imports
import numpy as np
from scipy import optimize
import scipy.sparse as sp

from moi import flp_fit
from moi.gage_statistics import daily_gage_values, study_period, swot_ordinal_days
from moi.sfoi_math_core import (
    adjust_lsq_bias_correlated_sparse,
    adjust_lsq_mult_sparse,
    build_sparse_sfoi_problem,
    estimate_q_uncertainty_rel,
)

class Integrate:
    """Integrates reach-level FLPE algorithm data using Fast Sparse SFOI core.
    Maintains 100% downstream compatibility with Output.py expectations.
    """

    def __init__(
        self,
        alg_dict,
        basin_dict,
        sos_dict,
        sword_dict,
        obs_dict,
        params_dict,
        Branch,
        VerboseFlag,
        gage_dict=None,
        corridors_dict=None,
    ):
        self.alg_dict = alg_dict
        self.basin_dict = basin_dict
        self.obs_dict = obs_dict
        self.sword_dict = sword_dict
        self.params_dict = params_dict
        self.sos_dict = sos_dict
        self._use_sos_gage_fallback = gage_dict is None
        self.gage_dict = {} if gage_dict is None else dict(gage_dict)
        # The pseudo-gages are already inside gage_dict by the time we get
        # here; this is kept only so the integrator can report on them.
        self.corridors_dict = {} if corridors_dict is None else dict(corridors_dict)
        self.Branch = Branch
        self.VerboseFlag = VerboseFlag
        self.junctions = []
        self.GoodFLPE = {}
        self.mass_diag_static = None
        self.reach_epsilons = {}
        self.gage_diagnostics = {}
        # Run-level reports.  A global run needs to be able to say which basins
        # went wrong and how, without anyone re-reading stdout for a traceback.
        self.topology_report = {}
        self.flp_fit_report = {}
        self.flp_unavailable_report = {}
        self.unconverged_solves = []
        self.flp_hydrograph_repairs = 0
        
        self.integ_dict = {
            "pre_q_mean": np.array([]),
            "q_mean": np.array([]),
            "gage_constraints": {},
            "bias_correction": {},
            "solver_reuse": {},
            "flpe": {
                "busboi" : np.array([]),
                "hivdi" : np.array([]),
                "metroman" : np.array([]),
                "momma" : np.array([]),
                "sad" : np.array([]),
                "sic4dvar" : np.array([])
            }
        }

        self.patch_input_deficiencies()

        # if self.VerboseFlag: print('getting pre mean q')
        self.get_pre_mean_q()

        if self.Branch == 'constrained':
            self.prepare_gage_constraints()

    def patch_input_deficiencies(self):
        """
        [CRITICAL] Silently fixes dict structures so Output.py won't throw KeyErrors.
        Output.py HARD requires the 'integrator' dict and specific parameter keys 
        for ALL reaches (even unobserved ones), which Input.py fails to create.
        """
        for alg in self.alg_dict:
            for reach in self.basin_dict['reach_ids_all']:
                if reach not in self.alg_dict[alg]:
                    self.alg_dict[alg][reach] = {'s1-flpe-exists': False, 'qbar': np.nan, 'q33': np.nan}
                
                # Pre-build the integrator dict with NaNs to satisfy Output.py
                if 'integrator' not in self.alg_dict[alg][reach]:
                    # Determine a safe 'nt' for the dummy q array
                    nt = self.obs_dict.get(reach, {}).get('nt', 1)
                    if not isinstance(nt, int) or nt < 1: nt = 1
                    
                    self.alg_dict[alg][reach]['integrator'] = {
                        'qbar': np.nan,
                        'q33': np.nan,
                        'sbQ_rel': np.nan,
                        'q': np.full((1, nt), np.nan)
                    }
                    
                    # Fill algorithm-specific parameter requirements for Output.py
                    if alg == 'busboi':
                        self.alg_dict[alg][reach]['integrator'].update({'n': np.nan, 'a0': np.nan})
                    elif alg == 'hivdi':
                        self.alg_dict[alg][reach]['integrator'].update({'Abar': np.nan, 'alpha': np.nan, 'beta': np.nan})
                    elif alg == 'metroman':
                        self.alg_dict[alg][reach]['integrator'].update({'a0': np.nan, 'na': np.nan, 'x1': np.nan})
                    elif alg == 'momma':
                        self.alg_dict[alg][reach]['integrator'].update({'B': np.nan, 'H': np.nan, 'Save': np.nan})
                    elif alg == 'sad':
                        self.alg_dict[alg][reach]['integrator'].update({'n': np.nan, 'a0': np.nan})
                    elif alg == 'sic4dvar':
                        self.alg_dict[alg][reach]['integrator'].update({'n': np.nan, 'a0': np.nan})

    def get_pre_mean_q(self):
        for alg in self.alg_dict:
            for reach in self.alg_dict[alg]:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    reach_data = self.alg_dict[alg][reach]
                    has_flpe = bool(reach_data.get('s1-flpe-exists', False))
                    qbar = np.nan
                    q33 = np.nan
                    if has_flpe:
                        q_val = reach_data.get('q', np.nan)
                        qbar = np.nanmean(q_val)
                        q33 = np.nanquantile(q_val, .33)

                    qbar_is_flpe = bool(has_flpe and np.isfinite(qbar))
                    q33_is_flpe = bool(has_flpe and np.isfinite(q33))
                    if not qbar_is_flpe:
                        qbar = self.sos_dict[str(reach)].get('Qbar', np.nan)
                    if not q33_is_flpe:
                        q33 = self.sos_dict[str(reach)].get('q33', np.nan)

                    reach_data['qbar'] = qbar
                    reach_data['q33'] = q33
                    # Preserve provenance after numerical fallback. Without
                    # these fields, a finite SoS prior is indistinguishable
                    # from a genuine FLPE estimate later in system assembly.
                    reach_data['qbar_source'] = (
                        'FLPE' if qbar_is_flpe else 'Prior'
                    )
                    reach_data['q33_source'] = (
                        'FLPE' if q33_is_flpe else 'Prior'
                    )

    @staticmethod
    def _swot_ordinal_days(times):
        return swot_ordinal_days(times)

    def _merge_sos_gages(self):
        """Use legacy SoS gages only where no explicit SVS gage was loaded."""
        if not getattr(self, '_use_sos_gage_fallback', True):
            return
        for reach, reach_data in self.sos_dict.items():
            reach = str(reach)
            if reach in self.gage_dict:
                continue
            gage = reach_data.get('gage') if isinstance(reach_data, dict) else None
            if not isinstance(gage, dict) or 'Q' not in gage or 't' not in gage:
                continue
            self.gage_dict[reach] = {
                'source': gage.get('source', 'SoS'),
                'station_id': gage.get('station_id', ''),
                't': np.asarray(gage['t']),
                'Q': np.asarray(gage['Q']),
            }

    def prepare_gage_constraints(self):
        """Use a common raw-SWOT period for real gages; preserve pseudo-gages."""
        self._merge_sos_gages()
        params = self.params_dict
        mode = params.get('Gage_Statistic_Mode')
        if mode is None:
            # Preserve explicit settings used by older library callers.
            if 'Gage_Match_SWOT_Days' in params:
                mode = 'swot_days' if params['Gage_Match_SWOT_Days'] else 'full_record'
            else:
                mode = 'period'
        if mode not in ('period', 'swot_days', 'full_record'):
            raise ValueError(f'Unknown Gage_Statistic_Mode: {mode!r}')
        min_samples = int(params.get('Gage_Min_Matched_Samples', 1))
        min_coverage = float(params.get('Gage_Min_Period_Coverage', 0.20))
        if min_samples < 1:
            raise ValueError('Gage_Min_Matched_Samples must be at least 1')
        if not np.isfinite(min_coverage) or not 0.0 <= min_coverage <= 1.0:
            raise ValueError('Gage_Min_Period_Coverage must be in [0, 1]')

        first = last = None
        real_gages = any(g.get('source') != 'corridors' for g in self.gage_dict.values())
        if mode == 'period' and (real_gages or params.get('Gage_Period_Start')
                                 or params.get('Gage_Period_End')):
            first, last = study_period(
                self.obs_dict, params.get('Gage_Period_Start'),
                params.get('Gage_Period_End'))
        period_days = last - first + 1 if first is not None else None
        report = {
            'statistic_mode': mode,
            'period_start': datetime.date.fromordinal(first).isoformat() if first else None,
            'period_end': datetime.date.fromordinal(last).isoformat() if last else None,
            'period_days': period_days,
            'period_source': params.get('Gage_Period_Source', 'raw_observations_with_optional_overrides'),
            'min_period_coverage': min_coverage,
            'reaches': {},
        }
        all_swot_days = np.unique(np.concatenate([
            self._swot_ordinal_days(obs.get('t', []))
            for obs in self.obs_dict.values()
        ])) if self.obs_dict else np.array([], dtype=np.int64)
        prepared = {}

        for reach, gage in self.gage_dict.items():
            reach = str(reach)
            pseudo = gage.get('source') == 'corridors'
            gage_mode = 'swot_days' if pseudo else mode
            diagnostic = {
                'station_id': str(gage.get('station_id', '')),
                'source': str(gage.get('source', 'unknown')),
                'statistic_mode': gage_mode,
                'status': 'no_valid_gage_data',
                'n_valid_days': 0,
                'period_coverage': None,
            }
            report['reaches'][reach] = diagnostic
            group = str(gage.get('group', '')).strip().lower()
            if group and group != 'calibration' and not pseudo:
                diagnostic['status'] = 'not_calibration'
                continue
            days, q = daily_gage_values(
                gage.get('t', []), gage.get('Q', []),
                include_zero=gage_mode == 'period')
            if not q.size:
                continue

            if gage_mode == 'period':
                in_period = (days >= first) & (days <= last)
                days, q = days[in_period], q[in_period]
                diagnostic['n_valid_days'] = int(q.size)
                diagnostic['period_coverage'] = float(q.size / period_days)
                if not q.size:
                    diagnostic['status'] = 'no_gage_data_in_period'
                    continue
                diagnostic['first_valid_date'] = datetime.date.fromordinal(int(days[0])).isoformat()
                diagnostic['last_valid_date'] = datetime.date.fromordinal(int(days[-1])).isoformat()
                if diagnostic['period_coverage'] < min_coverage:
                    diagnostic['status'] = 'insufficient_period_coverage'
                    continue
            elif gage_mode == 'swot_days':
                obs = self.obs_dict.get(reach)
                targets = (self._swot_ordinal_days(obs.get('t', []))
                           if obs is not None else all_swot_days)
                matched = np.isin(days, np.unique(targets))
                if (matched.sum() < min_samples and not pseudo
                        and params.get('Gage_Allow_Full_Record_Fallback', False)):
                    diagnostic['statistic_mode'] = 'full_record_fallback'
                else:
                    days, q = days[matched], q[matched]
            diagnostic['n_valid_days'] = int(q.size)
            if q.size < min_samples:
                diagnostic['status'] = 'too_few_samples'
                continue

            prepared_gage = dict(gage)
            prepared_gage['Qbar'] = float(np.mean(q))
            prepared_gage['q33'] = float(np.quantile(q, 0.33))
            prepared_gage['n_matched'] = int(q.size)
            diagnostic.update({
                'status': 'included',
                'Qbar': prepared_gage['Qbar'],
                'q33': prepared_gage['q33'],
                'first_valid_date': datetime.date.fromordinal(int(days[0])).isoformat(),
                'last_valid_date': datetime.date.fromordinal(int(days[-1])).isoformat(),
            })
            prepared[reach] = prepared_gage

        self.gage_dict = prepared
        if not hasattr(self, 'integ_dict'):
            self.integ_dict = {}
        self.integ_dict['gage_preparation'] = report
        # Print the scientific target even when verbose solver logging is off.
        if first is not None:
            print(f'Gage study period: {report["period_start"]} .. '
                  f'{report["period_end"]} (inclusive UTC; '
                  f'minimum coverage {min_coverage:.0%})')
        if self.VerboseFlag:
            print(f'Prepared {len(self.gage_dict)} independent gage constraints')

    def build_gage_observation_rows(self, problem, FlowLevel):
        """Build H_g rows selecting physical Q states for gage flow statistics."""
        nvar = problem['A_obs'].shape[1]
        if self.Branch != 'constrained' or FlowLevel not in ('Mean', 'q33'):
            return {
                'A': sp.csr_matrix((0, nvar)),
                'L': np.array([], dtype=float),
                'cov': np.array([], dtype=float),
                'reach_ids': [],
                'station_ids': [],
            }

        reach_index = {
            str(reach): i for i, reach in enumerate(self.basin_dict['reach_ids_all'])
        }
        rows, cols, data = [], [], []
        values, covariances, reaches, stations = [], [], [], []
        default_cov = float(self.params_dict.get('Gage_Uncertainty', 0.10))
        value_key = 'Qbar' if FlowLevel == 'Mean' else 'q33'

        for reach, gage in self.gage_dict.items():
            index = reach_index.get(str(reach))
            value = float(gage.get(value_key, np.nan))
            if index is None or not np.isfinite(value) or value < 0:
                continue
            row = len(values)
            rows.append(row)
            cols.append(index)
            data.append(1.0)
            values.append(value)
            covariance = float(gage.get('relative_uncertainty', default_cov))
            covariances.append(max(covariance, 1.0e-6))
            reaches.append(str(reach))
            stations.append(str(gage.get('station_id', '')))

        return {
            'A': sp.csr_matrix((data, (rows, cols)), shape=(len(values), nvar)),
            'L': np.asarray(values, dtype=float),
            'cov': np.asarray(covariances, dtype=float),
            'reach_ids': reaches,
            'station_ids': stations,
        }

    def pull_sword_attributes_for_reach(self, k):
         sword_data_reach = {}
         for key in self.sword_dict:
             if np.shape(self.sword_dict[key]) == (self.sword_dict['num_reaches'],):
                 sword_data_reach[key] = self.sword_dict[key][k]
         for key in self.sword_dict:            
             if key == 'rch_id_up':
                 sword_data_reach[key] = self.sword_dict[key][0:sword_data_reach['n_rch_up'], k]
             elif key == 'rch_id_dn':
                 sword_data_reach[key] = self.sword_dict[key][0:sword_data_reach['n_rch_down'], k]
             elif key == 'swot_orbits':
                 sword_data_reach[key] = self.sword_dict[key][0:sword_data_reach['swot_obs'], k]
         return sword_data_reach

    def _sword_index(self, reach):
         """Row of this reach in the SWORD tables, or None if it is absent.

         ``np.argwhere(...)[0, 0]`` raises IndexError on a reach the SWORD file
         does not contain, which killed the whole basin -- every algorithm, both
         flow levels -- over one bad link.  A missing reach is a data problem
         worth reporting loudly; it is not worth losing the other 600 reaches
         for.
         """
         try:
             hits = np.argwhere(self.sword_dict['reach_id'] == np.int64(reach))
         except Exception:
             return None
         if hits.size == 0:
             return None
         return int(hits[0, 0])

    def ChecksPriorToAddingJunction(self, junction_to_check):
         AlreadyExists = False
         for junction in self.junctions:
             if junction['upflows'] == junction_to_check['upflows'] and junction['downflows'] == junction_to_check['downflows']: 
                 AlreadyExists = True    
         AllReachesInReachFile = True
         for r in junction_to_check['upflows']:
             if str(r) not in self.basin_dict['reach_ids_all']:
                 AllReachesInReachFile = False
         for r in junction_to_check['downflows']:
             if str(r) not in self.basin_dict['reach_ids_all']:
                 AllReachesInReachFile = False            
         return AlreadyExists, AllReachesInReachFile

    def CreateJunctionList(self):
         self.junctions = list()
         self.junctions_valid = True
         missing_from_sword = []
         bifurcating = []
         dangling = []
         isolated = []

         for reach in self.basin_dict['reach_ids_all']:
             reach = np.int64(reach)
             k = self._sword_index(reach)
             if k is None:
                 missing_from_sword.append(str(reach))
                 self.junctions_valid = False
                 continue
             sword_data_reach = self.pull_sword_attributes_for_reach(k) 

             # Topology pre-check, gathered while we are already walking the
             # network.  These are the shapes that make a basin hard to solve;
             # naming them up front beats inferring them from a solver failure.
             n_up = int(sword_data_reach['n_rch_up'])
             n_dn = int(sword_data_reach['n_rch_down'])
             if n_dn > 1:
                 bifurcating.append(str(reach))
             if n_up == 0 and n_dn == 0:
                 isolated.append(str(reach))
             for neighbour in (list(sword_data_reach['rch_id_up'][:n_up])
                               + list(sword_data_reach['rch_id_dn'][:n_dn])):
                 if neighbour and str(neighbour) not in self.basin_dict['reach_ids_all']:
                     dangling.append(str(reach))
                     break

             # Upstream
             junction_up = {'originating_reach_id': reach, 'upflows': list()}
             for i in range(sword_data_reach['n_rch_up']):
                 junction_up['upflows'].append(sword_data_reach['rch_id_up'][i])
       
             if len(junction_up['upflows']) > 0:
                 junction_up['downflows'] = list()
                 if not any(junction_up['upflows']):
                    self.junctions_valid = False
                    continue
                 kup = self._sword_index(junction_up['upflows'][0])
                 if kup is None:
                     missing_from_sword.append(str(junction_up['upflows'][0]))
                     self.junctions_valid = False
                     continue
                 sword_data_reach_up = self.pull_sword_attributes_for_reach(kup)
                 for j in range(sword_data_reach_up['n_rch_down']):
                     junction_up['downflows'].append(sword_data_reach_up['rch_id_dn'][j])
                 AlreadyExists, AllReachesInReachFile = self.ChecksPriorToAddingJunction(junction_up)
                 if not AlreadyExists and AllReachesInReachFile:
                     self.junctions.append(junction_up)

             # Downstream
             junction_dn = {'originating_reach_id': reach, 'downflows': list()}
             for i in range(sword_data_reach['n_rch_down']):
                 junction_dn['downflows'].append(sword_data_reach['rch_id_dn'][i])            

             if len(junction_dn['downflows']) > 0:
                 junction_dn['upflows'] = list()
                 if not any(junction_dn['downflows']):
                    self.junctions_valid = False
                    continue
                 kdn = self._sword_index(junction_dn['downflows'][0])
                 if kdn is None:
                     missing_from_sword.append(str(junction_dn['downflows'][0]))
                     self.junctions_valid = False
                     continue
                 sword_data_reach_dn = self.pull_sword_attributes_for_reach(kdn)
                 for j in range(sword_data_reach_dn['n_rch_up']):
                     junction_dn['upflows'].append(sword_data_reach_dn['rch_id_up'][j])
                 AlreadyExists, AllReachesInReachFile = self.ChecksPriorToAddingJunction(junction_dn)
                 if not AlreadyExists and AllReachesInReachFile:
                     self.junctions.append(junction_dn) 

         self.topology_report = {
             'n_reaches': len(self.basin_dict['reach_ids_all']),
             'n_junctions': len(self.junctions),
             'junctions_valid': bool(self.junctions_valid),
             'missing_from_sword': sorted(set(missing_from_sword)),
             'bifurcating_reaches': sorted(set(bifurcating)),
             'dangling_reaches': sorted(set(dangling)),
             'isolated_reaches': sorted(set(isolated)),
         }
         if self.VerboseFlag:
             r = self.topology_report
             print('  topology: %d reaches, %d junctions, %d bifurcating, '
                   '%d dangling, %d isolated, %d missing from SWORD'
                   % (r['n_reaches'], r['n_junctions'],
                      len(r['bifurcating_reaches']), len(r['dangling_reaches']),
                      len(r['isolated_reaches']), len(r['missing_from_sword'])))
             if r['missing_from_sword']:
                 print('    missing from SWORD: '
                       + ', '.join(r['missing_from_sword'][:10])
                       + (' ...' if len(r['missing_from_sword']) > 10 else ''))


    def _summary(self, name, values):
        arr = np.asarray(values, dtype=float).ravel()
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return f'{name}: count={arr.size}, finite=0'
        return (
            f'{name}: count={arr.size}, finite={finite.size}, '
            f'min={np.nanmin(finite):.6g}, p05={np.nanpercentile(finite, 5):.6g}, '
            f'median={np.nanmedian(finite):.6g}, p95={np.nanpercentile(finite, 95):.6g}, '
            f'max={np.nanmax(finite):.6g}'
        )

    @staticmethod
    def _prior_only_solver_signature(
        A,
        L,
        cov,
        A_eq,
        b_eq,
        lb,
        ub,
        x0,
        idxbad,
        fixed_weight,
        robust_eligible,
    ):
        """Return an exact signature for safe reuse of a prior-only solve.

        The signature includes every numerical problem input. Two algorithm
        labels therefore share a solver result only when they have no genuine
        FLPE observations and their ordinary WLS systems are identical.
        """

        def dense_signature(values):
            if values is None:
                return None
            array = np.ascontiguousarray(np.asarray(values))
            return array.shape, array.dtype.str, array.tobytes()

        def sparse_signature(matrix):
            if matrix is None:
                return None
            matrix = sp.csr_matrix(matrix)
            return (
                matrix.shape,
                matrix.indptr.tobytes(),
                matrix.indices.tobytes(),
                matrix.data.tobytes(),
            )

        return (
            sparse_signature(A),
            dense_signature(L),
            dense_signature(cov),
            sparse_signature(A_eq),
            dense_signature(b_eq),
            dense_signature(lb),
            dense_signature(ub),
            dense_signature(x0),
            dense_signature(idxbad),
            dense_signature(fixed_weight),
            dense_signature(robust_eligible),
        )

    def _print_initial_state(self, alg, FlowLevel, Qbar, sigQ, facc, datasource, problem):
        if not self.VerboseFlag:
            return
        sources, counts = np.unique(np.asarray(datasource, dtype=str), return_counts=True)
        source_msg = ', '.join([f'{src}={cnt}' for src, cnt in zip(sources, counts)])
        print(f'      [input] {alg} {FlowLevel}: {source_msg}')
        print(f'      [input] {self._summary("Qbar_input", Qbar)}')
        print(f'      [input] {self._summary("sigQ_input", sigQ)}')
        print(f'      [input] {self._summary("facc", facc)}')
        print(f'      [input] {self._summary("R_prior", problem.get("R_prior", []))}')

    def _print_reach_results(self, alg, FlowLevel, Qbar, Qintegrator, residual, stdQc_rel, datasource, result=None):
        if not self.VerboseFlag:
            return
        print(f'      [result] {alg} {FlowLevel} reach-level values begin')
        print('      [result] reach_id,source,Q_input,Q_integrator,residual,sbQ_rel')
        for i, reach in enumerate(self.basin_dict['reach_ids_all']):
            sbq = stdQc_rel[i] if FlowLevel == 'Mean' and i < len(stdQc_rel) else np.nan
            print(
                f'      [result] {reach},{datasource[i]},'
                f'{Qbar[i]:.12g},{Qintegrator[i]:.12g},{residual[i]:.12g},{sbq:.12g}'
            )
        print(f'      [result] {alg} {FlowLevel} reach-level values end')
        if result is not None:
            print(f'      [result] {self._summary("final_V", result.V)}')
            print(f'      [result] {self._summary("final_W", result.W)}')



    def _flpe_relative_uncertainty(self, alg, reach, facc_value):
        """Relative uncertainty to weight one FLPE estimate by in the solve.

        Three models, selected by ``SFOI_Uncertainty_Model``:

        ``step`` (default)
            The historical three-way split on drainage area: 20% above
            5000 km2, 35% above 500, 75% below.  Kept as the default so this
            change cannot move ``qbar_basinScale`` until someone asks it to --
            the canary matrix's zero-drift gate depends on that.

        ``continuous``
            ``sigma_rel = a * facc**-b``, clipped.  The defaults ``a=1.584``,
            ``b=0.243`` are the power law through the two step boundaries
            (0.20 at facc=5000, 0.35 at facc=500), so it reproduces the step
            model's intent without its discontinuities -- two neighbouring
            reaches at 4999 and 5001 km2 currently get weights differing by a
            factor of nearly two for no physical reason.  These constants are
            placeholders until they are calibrated against gaged-reach
            residuals; the canary runs already contain the data to do that.

        ``SFOI_Use_Algorithm_Uncertainty`` additionally prefers an uncertainty
        the algorithm reported for itself, when one is present.  MetroMan
        carries a posterior covariance and BUSBOI an MCMC spread, both of which
        say more about a specific reach than drainage area does.  Input.py does
        not read either yet, so this path is inert until it populates
        ``alg_dict[alg][reach]['qbar_sigma_rel']`` -- deliberately, rather than
        guessing at upstream variable names that have not been checked.
        """
        if self.params_dict.get('SFOI_Use_Algorithm_Uncertainty', False):
            reported = self.alg_dict.get(alg, {}).get(reach, {}).get(
                'qbar_sigma_rel', np.nan)
            try:
                reported = float(reported)
            except (TypeError, ValueError):
                reported = np.nan
            if np.isfinite(reported) and 0. < reported < 5.:
                return float(np.clip(
                    reported,
                    self.params_dict.get('SFOI_Uncertainty_Min', 0.10),
                    self.params_dict.get('SFOI_Uncertainty_Max', 1.00),
                ))

        if self.params_dict.get('SFOI_Uncertainty_Model', 'step') == 'continuous':
            a = float(self.params_dict.get('SFOI_Uncertainty_A', 1.584))
            b = float(self.params_dict.get('SFOI_Uncertainty_B', 0.243))
            lo = float(self.params_dict.get('SFOI_Uncertainty_Min', 0.15))
            hi = float(self.params_dict.get('SFOI_Uncertainty_Max', 0.90))
            if np.isfinite(facc_value) and facc_value > 0.:
                with np.errstate(all='ignore'):
                    return float(np.clip(a * facc_value ** (-b), lo, hi))
            return hi

        if facc_value > 5000:
            return 0.20
        if facc_value > 500:
            return 0.35
        return 0.75

    def initialize_integration_vars(self, alg, FlowLevel, PreviousResiduals, n):
        Qbar = np.full(n, np.nan, dtype=float)
        sigQ = np.full(n, np.nan, dtype=float)
        facc = np.full(n, np.nan, dtype=float)
        runoff = np.full(n, np.nan, dtype=float)
        datasource = []
        prior_uncertainty = float(
            self.params_dict.get(
                'Prior_Uncertainty',
                self.params_dict.get('FLPE_Uncertainty', 0.6),
            )
        )

        value_key = 'qbar' if FlowLevel == 'Mean' else 'q33'
        source_key = 'qbar_source' if FlowLevel == 'Mean' else 'q33_source'
        sos_key = 'Qbar' if FlowLevel == 'Mean' else 'q33'

        for i, reach in enumerate(self.basin_dict['reach_ids_all']):
            k = self._sword_index(reach)
            # A reach missing from SWORD has no drainage area; leave it NaN and
            # let the fill pass below substitute the basin median, rather than
            # raising IndexError and losing every reach in the basin.
            facc[i] = (
                self.pull_sword_attributes_for_reach(k)['facc']
                if k is not None else np.nan
            )
            reach_data = self.alg_dict[alg].get(reach, {})
            value = reach_data.get(value_key, np.nan)
            if np.ma.is_masked(value):
                value = np.nan
            source = reach_data.get(source_key)
            if source is None:
                source = (
                    'FLPE'
                    if reach_data.get('s1-flpe-exists', False)
                    and np.isfinite(value)
                    else 'Prior'
                )

            prior_value = self.sos_dict.get(str(reach), {}).get(sos_key, np.nan)
            if np.ma.is_masked(prior_value):
                prior_value = np.nan

            # Screen only genuine FLPE estimates. If one fails, fall back to
            # the named SoS prior and preserve that provenance explicitly.
            if source == 'FLPE':
                # An FLPE estimate this far from the SoS climatology is not an
                # estimate, it is a failure wearing an estimate's variable name.
                # 10 sigma is extremely permissive -- the canary run found a
                # reach exporting 2.27e4 x the integrated mean and this gate let
                # it through -- so it is now a parameter rather than a literal.
                nstdev = float(self.params_dict.get('FLPE_Outlier_Nstdev', 10.0))
                if (
                    not np.isfinite(value)
                    or (
                        np.isfinite(prior_value)
                        and abs(value - prior_value)
                        > abs(prior_value)
                        * self.params_dict.get('FLPE_Uncertainty', 0.6)
                        * nstdev
                    )
                ):
                    value = prior_value
                    source = 'Prior'
            elif not np.isfinite(value):
                value = prior_value

            Qbar[i] = value
            datasource.append(source if np.isfinite(value) else 'None')

            if source == 'FLPE' and np.isfinite(value):
                dynamic_unc = self._flpe_relative_uncertainty(alg, reach, facc[i])

                if (
                    self.params_dict.get('use_previous_residual_weighting', False)
                    and not np.isnan(PreviousResiduals[alg][i])
                ):
                    raw_sig = max(
                        abs(PreviousResiduals[alg][i]), abs(Qbar[i]) * 0.01
                    ) ** (-(self.params_dict.get('norm', 2.0) - 2.0))
                    sigQ[i] = min(raw_sig, abs(Qbar[i]) * dynamic_unc * 2.0)
                else:
                    sigQ[i] = abs(Qbar[i]) * dynamic_unc
            elif np.isfinite(value):
                sigQ[i] = abs(Qbar[i]) * prior_uncertainty

        valid = np.isfinite(Qbar) & np.isfinite(facc) & (facc > 0)
        runoff[valid] = Qbar[valid] / facc[valid] / 1000**2 * 86400 * 365
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            runoff_avg = np.nanmean(runoff)
        if not np.isfinite(runoff_avg):
            runoff_avg = 315.36

        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)
            facc_median = float(np.nanmedian(facc))
        if not np.isfinite(facc_median) or facc_median <= 0.:
            facc_median = 1000.0

        for i in range(n):
            if not np.isfinite(facc[i]) or facc[i] <= 0.:
                facc[i] = facc_median
            if not np.isfinite(Qbar[i]):
                Qbar[i] = runoff_avg * facc[i] * 1000**2 / 86400 / 365
                sigQ[i] = Qbar[i] * self.params_dict.get('Fill_Uncertainty', 1.0)
                datasource[i] = 'Fill'

        bignumber = 1.0e9
        sigQmin = 10.0
        for i in range(n):
            if Qbar[i] == 0.0 and np.isnan(PreviousResiduals[alg][i]):
                sigQ[i] = bignumber
            if sigQ[i] < sigQmin:
                sigQ[i] = sigQmin
            if np.isinf(PreviousResiduals[alg][i]):
                Qbar[i] = 5.0
                sigQ[i] = 0.1

        real_flpe_mask = np.asarray(datasource, dtype=str) == 'FLPE'
        self.GoodFLPE[alg] = bool(np.any(real_flpe_mask))
        input_data_ok = bool(np.all(np.isfinite(Qbar)) and np.all(np.isfinite(sigQ)))
        return (
            Qbar,
            sigQ,
            input_data_ok,
            facc,
            datasource,
            real_flpe_mask,
        )

    @staticmethod
    def _augmented_result_is_usable(result):
        """Whether a bias/correlation fit is trustworthy enough to export.

        ``result.converged`` (see ``adjust_lsq_bias_correlated_sparse``)
        already requires the physical (Q, R) state -- the only part of the
        fit that ``Qintegrator`` ever reads -- to have held still for
        several consecutive iterations with a sane variance of unit
        weight. A fit that never reaches that bar is a genuinely unresolved
        estimation problem (e.g. too few real FLPE rows to identify a
        per-region correlation effect, or a topology the mass-conservation
        rows do not describe well), not a numerical-tolerance nuisance, so
        it is discarded here rather than exported: the caller falls back to
        the plain multiplicative solver instead of losing the whole basin.
        """
        return bool(getattr(result, 'converged', False))

    def _run_plain_solver(
        self,
        n,
        problem,
        solver_A,
        solver_L,
        solver_cov,
        solver_A_eq,
        solver_b_eq,
        n_soft_mass_rows,
        gage_obs,
        fixed_weight,
        robust_eligible,
    ):
        """Run the ordinary (non-augmented) multiplicative-error solver.

        Shared by the normal ungaged/uncorrelated dispatch and by the
        bias/correlation fallback path, so both call it with identical
        arguments instead of keeping two copies of this argument list in
        sync.
        """
        return adjust_lsq_mult_sparse(
            A_obs=solver_A,
            L=solver_L,
            cov=solver_cov,
            A_eq=solver_A_eq,
            b_eq=solver_b_eq,
            lb=problem['lb'],
            ub=problem.get('ub', None),
            x0=problem['x0'],
            idxbad=problem.get('idxbad', None),
            maxiter=self.params_dict.get('SFOI_Maxiter', 20),
            change_thresh=self.params_dict.get('SFOI_Change_Thresh', 0.05),
            inner_itermax=self.params_dict.get('SFOI_Inner_Maxiter', 15),
            outlier_limit=self.params_dict.get('SFOI_Outlier_Limit', 2.5),
            alpha=self.params_dict.get('SFOI_Alpha', 0.05),
            verbose=self.VerboseFlag,
            theta_floor=self.params_dict.get('SFOI_Theta_Floor', 5.0),
            w_max=self.params_dict.get('SFOI_W_Max', 1.0e6),
            n_reaches=n,
            n_regions=problem['K_regions'],
            n_soft_mass_rows=n_soft_mass_rows,
            n_gage_rows=gage_obs['A'].shape[0],
            fixed_weight_mask=fixed_weight,
            robust_eligible_mask=robust_eligible,
        )

    def _augmented_solver_features(
        self, FlowLevel, n_gage_rows, n_real_flpe_rows=None
    ):
        """Enable bias/correlation only where calibration gages identify them.

        An ungaged basin has no independent observation that can distinguish a
        systematic FLPE bias or a regional correlation effect from the physical
        discharge state. Such basins therefore use the ordinary MOI solver.
        """
        configured_levels = self.params_dict.get(
            'SFOI_Bias_Flow_Levels', ('Mean',)
        )
        if isinstance(configured_levels, str):
            configured_levels = {
                value.strip()
                for value in configured_levels.split(',')
                if value.strip()
            }
        else:
            configured_levels = set(configured_levels)

        has_identifying_gage = (
            self.Branch == 'constrained'
            and int(n_gage_rows) > 0
            and FlowLevel in configured_levels
            and (
                n_real_flpe_rows is None
                or int(n_real_flpe_rows) > 0
            )
        )
        bias_enabled = (
            has_identifying_gage
            and bool(self.params_dict.get('SFOI_Bias_Augmentation', True))
        )
        correlation_enabled = (
            has_identifying_gage
            and bool(self.params_dict.get('SFOI_Correlation_Enabled', True))
        )
        return bias_enabled, correlation_enabled

    def integrator_optimization_calcs(self, m, n, FlowLevel, PreviousResiduals):
        """Run sparse paper-style SFOI for each reach-scale FLPE algorithm.

        Rebuilt model:
            x = [Q_all, R_regions]

        Observations are Q_all and regional runoff pseudo-observations. Mass
        conservation is imposed only for dependent reaches, so source/headwater
        reaches keep the independent discharge degrees of freedom used by the
        paper's Q_ind parameters. The solver applies the paper-style
        multiplicative-error outer loop and robust outlier inner loop.
        """
        residuals = {}
        prior_only_solver_cache = {}
        for alg in self.alg_dict:
            if self.VerboseFlag:
                print(f'    RUNNING SPARSE PAPER-SFOI for {alg} ({FlowLevel})')

            (
                Qbar,
                sigQ,
                input_data_ok,
                facc,
                datasource,
                real_flpe_mask,
            ) = self.initialize_integration_vars(
                alg, FlowLevel, PreviousResiduals, n
            )
            u_conversion = 1000.0 / (365.25 * 24 * 3600)

            problem = self.build_soft_sfoi_system(n, Qbar, sigQ, facc, u_conversion)
            gage_obs = self.build_gage_observation_rows(problem, FlowLevel)
            self._print_initial_state(alg, FlowLevel, Qbar, sigQ, facc, datasource, problem)

            Success = False
            Qintegrator = np.full((n,), np.nan)
            stdQc_rel = np.full((n,), self.params_dict.get('FLPE_Uncertainty', 0.6), dtype=float)
            x_hat_saved = None
            result = None
            bias_enabled = False
            correlation_enabled = False

            if input_data_ok and self.junctions_valid:
                try:
                    use_hard_mass = bool(self.params_dict.get('SFOI_Hard_Mass', False))
                    if use_hard_mass:
                        solver_A = problem['A_obs']
                        solver_L = problem['L_obs']
                        solver_cov = problem['cov_obs']
                        solver_A_eq = problem['A_eq']
                        solver_b_eq = problem['b_eq']
                        n_soft_mass_rows = 0
                    else:
                        solver_A = problem['A_sfoi']
                        solver_L = problem['L_sfoi']
                        solver_cov = problem['cov_sfoi']
                        solver_A_eq = None
                        solver_b_eq = None
                        n_soft_mass_rows = problem['A_eq'].shape[0]

                    n_rows_before_gages = solver_A.shape[0]
                    if gage_obs['A'].shape[0] > 0:
                        solver_A = sp.vstack([solver_A, gage_obs['A']], format='csr')
                        solver_L = np.concatenate([solver_L, gage_obs['L']])
                        solver_cov = np.concatenate([solver_cov, gage_obs['cov']])

                    # FLPE and runoff observations remain robust-eligible. Gage
                    # rows are fixed-scale and protected from outlier rejection.
                    # Soft mass rows are also protected and fixed-scale so the
                    # inner loop cannot erase the physical coupling.
                    robust_eligible = np.ones(solver_L.size, dtype=bool)
                    fixed_weight = np.zeros(solver_L.size, dtype=bool)
                    if n_soft_mass_rows:
                        mass_start = problem['A_obs'].shape[0]
                        mass_stop = mass_start + n_soft_mass_rows
                        robust_eligible[mass_start:mass_stop] = False
                        fixed_weight[mass_start:mass_stop] = True
                    if gage_obs['A'].shape[0] > 0:
                        robust_eligible[n_rows_before_gages:] = False
                        fixed_weight[n_rows_before_gages:] = True

                    if self.VerboseFlag:
                        mode = 'hard A_eq' if use_hard_mass else 'Mike-style soft sparse A'
                        print(
                            f'      [solver] mode={mode}, rows={solver_A.shape[0]}, '
                            f'variables={solver_A.shape[1]}, soft_mass_rows={n_soft_mass_rows}, '
                            f'gage_rows={gage_obs["A"].shape[0]}'
                        )

                    bias_enabled, correlation_enabled = (
                        self._augmented_solver_features(
                            FlowLevel,
                            gage_obs['A'].shape[0],
                            int(np.sum(real_flpe_mask)),
                        )
                    )

                    cache_key = None
                    reused_from_algorithm = None
                    if not np.any(real_flpe_mask):
                        cache_key = self._prior_only_solver_signature(
                            solver_A,
                            solver_L,
                            solver_cov,
                            solver_A_eq,
                            solver_b_eq,
                            problem['lb'],
                            problem.get('ub', None),
                            problem['x0'],
                            problem.get('idxbad', None),
                            fixed_weight,
                            robust_eligible,
                        )
                        cached = prior_only_solver_cache.get(cache_key)
                        if cached is not None:
                            result = copy.deepcopy(cached['result'])
                            reused_from_algorithm = cached['algorithm']
                            result.reused_from_algorithm = reused_from_algorithm
                            self.integ_dict.setdefault('solver_reuse', {}).setdefault(
                                FlowLevel, {}
                            )[alg] = reused_from_algorithm
                            if self.VerboseFlag:
                                print(
                                    '      [solver] prior-only inputs match '
                                    f'{reused_from_algorithm}; reusing its result for {alg}'
                                )

                    if result is None and (bias_enabled or correlation_enabled):
                        # A handful of genuine FLPE rows cannot reliably pin
                        # down both a global bias and a per-region
                        # correlation effect -- basin 7118 (9 FLPE rows /
                        # 23 regions) and basin 7121 (4 / 8) chased exactly
                        # this during diagnosis. Rather than an all-or-
                        # nothing gate on FLPE count (which does not
                        # separate stable from unstable basins cleanly --
                        # some basins with even fewer FLPE rows behaved
                        # fine), scale the augmentation's own prior
                        # strength down smoothly as real evidence gets
                        # thinner, so it degrades toward the bias-free,
                        # uncorrelated model instead of chasing a
                        # near-unidentified estimate out to its box bounds.
                        n_real_flpe = int(np.sum(real_flpe_mask))
                        identification_reference = max(
                            float(
                                self.params_dict.get(
                                    'SFOI_Augmented_Identification_Reference',
                                    25.0,
                                )
                            ),
                            1.0,
                        )
                        identification_scale = float(
                            np.clip(
                                n_real_flpe / identification_reference, 0.0, 1.0
                            )
                        )
                        augmented_result = adjust_lsq_bias_correlated_sparse(
                            A_obs=solver_A,
                            L=solver_L,
                            cov=solver_cov,
                            n_reaches=n,
                            n_regions=problem['K_regions'],
                            flpe_eligible_mask=real_flpe_mask,
                            correlation_groups=problem['reach_regions'],
                            correlation_rho=(
                                self.params_dict.get('SFOI_Correlation_Rho', 0.20)
                                * identification_scale
                                if correlation_enabled
                                else 0.0
                            ),
                            bias_enabled=bias_enabled,
                            bias_prior_std=max(
                                self.params_dict.get(
                                    'SFOI_Bias_Prior_Std', 0.50
                                )
                                * identification_scale,
                                1.0e-3,
                            ),
                            bias_initial=self.params_dict.get(
                                'SFOI_Bias_Initial', 0.0
                            ),
                            bias_min=self.params_dict.get('SFOI_Bias_Min', -0.80),
                            bias_max=self.params_dict.get('SFOI_Bias_Max', 2.0),
                            correlation_effect_bound=self.params_dict.get(
                                'SFOI_Correlation_Effect_Bound', 8.0
                            ),
                            A_eq=solver_A_eq,
                            b_eq=solver_b_eq,
                            lb=problem['lb'],
                            ub=problem.get('ub', None),
                            x0=problem['x0'],
                            maxiter=self.params_dict.get(
                                'SFOI_Augmented_Maxiter', 50
                            ),
                            change_thresh=self.params_dict.get(
                                'SFOI_Augmented_Change_Thresh', 1.0e-2
                            ),
                            physical_rms_thresh=self.params_dict.get(
                                'SFOI_Augmented_Physical_RMS_Thresh', 1.0e-2
                            ),
                            physical_p95_thresh=self.params_dict.get(
                                'SFOI_Augmented_Physical_P95_Thresh', 2.0e-2
                            ),
                            bias_thresh=self.params_dict.get(
                                'SFOI_Augmented_Bias_Thresh', 1.0e-3
                            ),
                            effect_thresh=self.params_dict.get(
                                'SFOI_Augmented_Effect_Thresh', 1.0e-2
                            ),
                            robust_thresh=self.params_dict.get(
                                'SFOI_Augmented_Robust_Thresh', 1.0e-3
                            ),
                            robust_limit=self.params_dict.get(
                                'SFOI_Outlier_Limit', 2.5
                            ),
                            alpha=self.params_dict.get('SFOI_Alpha', 0.05),
                            robust_damping=self.params_dict.get(
                                'SFOI_Augmented_Robust_Damping', 0.5
                            ),
                            oscillation_damping=self.params_dict.get(
                                'SFOI_Augmented_Oscillation_Damping', 0.5
                            ),
                            oscillation_direction_threshold=self.params_dict.get(
                                'SFOI_Augmented_Oscillation_Direction_Threshold',
                                -0.5,
                            ),
                            minimum_step_relaxation=self.params_dict.get(
                                'SFOI_Augmented_Minimum_Step_Relaxation', 0.05
                            ),
                            relaxation_recovery=self.params_dict.get(
                                'SFOI_Augmented_Relaxation_Recovery', 1.25
                            ),
                            relaxation_recovery_patience=self.params_dict.get(
                                'SFOI_Augmented_Relaxation_Recovery_Patience', 3
                            ),
                            convergence_hold_iters=self.params_dict.get(
                                'SFOI_Augmented_Convergence_Hold_Iters', 3
                            ),
                            max_So_at_convergence=self.params_dict.get(
                                'SFOI_Augmented_So_Max', 25.0
                            ),
                            theta_floor=self.params_dict.get(
                                'SFOI_Theta_Floor', 5.0
                            ),
                            w_max=self.params_dict.get('SFOI_W_Max', 1.0e6),
                            fixed_weight_mask=fixed_weight,
                            robust_eligible_mask=robust_eligible,
                            verbose=self.VerboseFlag,
                        )
                        if self._augmented_result_is_usable(augmented_result):
                            result = augmented_result
                        else:
                            fallback_note = {
                                'algorithm': alg,
                                'flow_level': FlowLevel,
                                'status': str(
                                    getattr(augmented_result, 'status', 'unknown')
                                ),
                                'outer_iterations': int(
                                    getattr(
                                        augmented_result, 'outer_iterations', 0
                                    )
                                ),
                                'final_So': float(
                                    getattr(augmented_result, 'So', np.nan)
                                ),
                                'n_real_flpe_rows': n_real_flpe,
                                'identification_scale': identification_scale,
                            }
                            self.integ_dict.setdefault(
                                'solver_fallback', {}
                            ).setdefault(FlowLevel, {})[alg] = fallback_note
                            if self.VerboseFlag:
                                print(
                                    f'      [solver] {alg} {FlowLevel}: '
                                    'bias/correlation fit never reached a '
                                    f'stable physical state (status='
                                    f'{fallback_note["status"]}, So='
                                    f'{fallback_note["final_So"]:.3g}); '
                                    'falling back to the plain multiplicative '
                                    'solver for this alg/flow-level.'
                                )
                            bias_enabled = False
                            correlation_enabled = False

                    if result is None:
                        result = self._run_plain_solver(
                            n,
                            problem,
                            solver_A,
                            solver_L,
                            solver_cov,
                            solver_A_eq,
                            solver_b_eq,
                            n_soft_mass_rows,
                            gage_obs,
                            fixed_weight,
                            robust_eligible,
                        )

                    if cache_key is not None and reused_from_algorithm is None:
                        prior_only_solver_cache[cache_key] = {
                            'algorithm': alg,
                            'result': copy.deepcopy(result),
                        }

                    # A solve that merely ran out of iterations still
                    # produced finite values that looked like a normal
                    # answer.  Record it always.  Gate on it only when
                    # asked, so a global run can measure how many basins
                    # this affects before it starts rejecting them.
                    if not bool(getattr(result, 'converged', True)):
                        note = {
                            'algorithm': alg,
                            'flow_level': FlowLevel,
                            'status': str(getattr(result, 'status', 'unknown')),
                        }
                        self.unconverged_solves.append(note)
                        if self.VerboseFlag:
                            print('    WARNING: %s %s solver did not converge '
                                  '(%s)' % (alg, FlowLevel, note['status']))
                        if self.params_dict.get(
                            'SFOI_Require_Plain_Convergence', False
                        ):
                            raise RuntimeError(
                                'plain solver did not converge: %s' % note['status']
                            )

                    x_hat_saved = result.x
                    if x_hat_saved is not None and np.all(np.isfinite(x_hat_saved[:n])):
                        Qintegrator = np.clip(x_hat_saved[:n], 0.1, np.inf)
                        stdQc_rel = estimate_q_uncertainty_rel(
                            result,
                            n_reaches=n,
                            Qhat=Qintegrator,
                            fallback_rel=self.params_dict.get('FLPE_Uncertainty', 0.6),
                        )
                        Success = True
                        if hasattr(result, 'bias'):
                            final_iteration = (
                                result.diagnostics[-1]
                                if result.diagnostics
                                else {}
                            )
                            bias_diagnostic = {
                                'flow_level': FlowLevel,
                                'enabled': bool(result.bias_enabled),
                                'estimated_bias_fraction': float(result.bias),
                                'estimated_bias_percent': 100.0 * float(result.bias),
                                'bias_std_fraction': float(result.bias_std),
                                'correlation_rho': float(result.correlation_rho),
                                'correlation_effects': np.asarray(
                                    result.correlation_effects, dtype=float
                                ).tolist(),
                                'status': result.status,
                                'converged': bool(result.converged),
                                'outer_iterations': result.outer_iterations,
                                'last_delta': (
                                    float(result.delta[-1])
                                    if result.delta
                                    else np.nan
                                ),
                                'last_physical_rms_delta': float(
                                    final_iteration.get('physical_delta', np.nan)
                                ),
                                'last_physical_p95_delta': float(
                                    final_iteration.get(
                                        'physical_p95_delta', np.nan
                                    )
                                ),
                                'last_raw_delta': float(
                                    final_iteration.get('raw_delta', np.nan)
                                ),
                                'last_robust_delta': float(
                                    final_iteration.get('robust_delta', np.nan)
                                ),
                                'final_So': float(result.So),
                                'n_real_flpe_rows': int(
                                    np.sum(real_flpe_mask)
                                ),
                                'convergence_thresholds': dict(
                                    getattr(result, 'convergence_thresholds', {})
                                ),
                                'oscillation_events': int(
                                    getattr(result, 'oscillation_events', 0)
                                ),
                                'relaxation_recoveries': int(
                                    getattr(result, 'relaxation_recoveries', 0)
                                ),
                                'final_step_relaxation': float(
                                    getattr(result, 'step_relaxation', 1.0)
                                ),
                            }
                            self.integ_dict['bias_correction'].setdefault(alg, {})[
                                FlowLevel
                            ] = bias_diagnostic
                            if self.VerboseFlag:
                                print(
                                    '      [bias-correlation] '
                                    f'{alg} {FlowLevel}: '
                                    f'bias={bias_diagnostic["estimated_bias_percent"]:.3f}% '
                                    f'+/- {100.0 * bias_diagnostic["bias_std_fraction"]:.3f}%, '
                                    f'rho={bias_diagnostic["correlation_rho"]:.3f}'
                                )
                        if gage_obs['A'].shape[0] > 0:
                            gage_hat = np.asarray(gage_obs['A'] @ x_hat_saved).ravel()
                            diagnostics = []
                            observed_field = (
                                'observed_q_mean' if FlowLevel == 'Mean' else 'observed_q33'
                            )
                            estimated_field = (
                                'estimated_q_mean' if FlowLevel == 'Mean' else 'estimated_q33'
                            )
                            for j, reach in enumerate(gage_obs['reach_ids']):
                                observed = float(gage_obs['L'][j])
                                estimated = float(gage_hat[j])
                                diagnostic = {
                                    'reach_id': reach,
                                    'station_id': gage_obs['station_ids'][j],
                                    'flow_level': FlowLevel,
                                    'observed_value': observed,
                                    'estimated_value': estimated,
                                    'residual': observed - estimated,
                                    'residual_percent': 100.0 * (estimated - observed) / max(abs(observed), 1.0e-12),
                                    'relative_uncertainty': float(gage_obs['cov'][j]),
                                }
                                diagnostic[observed_field] = observed
                                diagnostic[estimated_field] = estimated
                                diagnostics.append(diagnostic)
                            self.gage_diagnostics.setdefault(alg, {})[FlowLevel] = diagnostics
                            self.integ_dict['gage_constraints'].setdefault(alg, {})[
                                FlowLevel
                            ] = diagnostics
                        if self.VerboseFlag:
                            print(f"      SFOI status={result.status}, outer_iters={result.outer_iterations}, delta_last={result.delta[-1] if result.delta else np.nan}")
                except Exception as e:
                    print(f"      Sparse paper-SFOI solver failed: {e}")
                    if bias_enabled or correlation_enabled:
                        # A basin still needs a qbar_basinscale estimate even
                        # when the bias/correlation augmentation itself blows
                        # up (e.g. a singular normal matrix on a topology its
                        # mass rows do not describe well). Fall back to the
                        # plain solver rather than losing every algorithm and
                        # flow level for the whole basin over one alg's
                        # augmented fit.
                        self.integ_dict.setdefault(
                            'solver_fallback', {}
                        ).setdefault(FlowLevel, {})[alg] = {
                            'algorithm': alg,
                            'flow_level': FlowLevel,
                            'status': f'exception: {e}',
                        }
                        try:
                            result = self._run_plain_solver(
                                n,
                                problem,
                                solver_A,
                                solver_L,
                                solver_cov,
                                solver_A_eq,
                                solver_b_eq,
                                n_soft_mass_rows,
                                gage_obs,
                                fixed_weight,
                                robust_eligible,
                            )
                            bias_enabled = False
                            correlation_enabled = False
                            if not bool(getattr(result, 'converged', True)):
                                self.unconverged_solves.append({
                                    'algorithm': alg,
                                    'flow_level': FlowLevel,
                                    'status': str(
                                        getattr(result, 'status', 'unknown')
                                    ),
                                })
                            x_hat_saved = result.x
                            if (
                                x_hat_saved is not None
                                and np.all(np.isfinite(x_hat_saved[:n]))
                            ):
                                Qintegrator = np.clip(
                                    x_hat_saved[:n], 0.1, np.inf
                                )
                                stdQc_rel = estimate_q_uncertainty_rel(
                                    result,
                                    n_reaches=n,
                                    Qhat=Qintegrator,
                                    fallback_rel=self.params_dict.get(
                                        'FLPE_Uncertainty', 0.6
                                    ),
                                )
                                Success = True
                        except Exception as fallback_exc:
                            print(
                                f"      Plain-solver fallback also failed "
                                f"for {alg} {FlowLevel}: {fallback_exc}"
                            )

            if Success and FlowLevel == 'Mean':
                if not hasattr(self, 'reach_epsilons'):
                    self.reach_epsilons = {}
                self.reach_epsilons[alg] = self.compute_mass_conservation_metrics(x_hat_saved, problem)

            residuals[alg] = Qbar - Qintegrator if Success else np.full((n,), np.nan)
            if Success:
                residuals[alg][Qintegrator < 0.] = np.inf
            self._print_reach_results(alg, FlowLevel, Qbar, Qintegrator, residuals[alg], stdQc_rel, datasource, result if Success else None)

            # Keep regional estimates (not Q/facc reconstructed after the solve).
            self._store_runoff_estimates(alg, FlowLevel, problem, x_hat_saved, Success)

            # Save data into dictionaries expected by Output.py.
            for i, reach in enumerate(self.basin_dict['reach_ids_all']):
                if reach in self.alg_dict[alg]:
                    if FlowLevel == 'Mean':
                        self.alg_dict[alg][reach]['integrator']['qbar'] = float(Qintegrator[i]) if Success else np.nan
                        self.alg_dict[alg][reach]['integrator']['sbQ_rel'] = float(stdQc_rel[i]) if Success else self.params_dict.get('FLPE_Uncertainty', 0.6)
                    elif FlowLevel == 'q33':
                        self.alg_dict[alg][reach]['integrator']['q33'] = float(Qintegrator[i]) if Success else np.nan

        return residuals

    def _store_runoff_estimates(self, alg, flow_level, problem, solution, success):
        """Map each regional runoff estimate onto its member reaches for export."""
        k = problem['K_regions']
        if k == 0:
            return
        n = problem['n_reaches']
        estimates = np.full(k, np.nan)
        if success and solution is not None:
            estimates[:] = np.asarray(solution).ravel()[n:n + k]
        suffix = flow_level.lower()
        for i, reach in enumerate(self.basin_dict['reach_ids_all']):
            if reach not in self.alg_dict[alg]:
                continue
            region = int(problem['reach_regions'][i])
            label = problem['region_labels'][region]
            integ = self.alg_dict[alg][reach].setdefault('integrator', {})
            integ['runoff_region_id'] = int(label)
            integ['runoff_region_prefix_length'] = int(
                self.params_dict.get('Runoff_Region_Prefix_Length', 6))
            integ['runoff_' + suffix] = float(estimates[region])
            integ['runoff_prior_' + suffix] = float(problem['R_prior'][region])

    def bam_objfun(self,params,obs,qbar_target,q33_target): 
        qbam=self.bam_flowlaw(params,obs)
        qbam_bar=np.nanmean(qbam)
        y=(qbam_bar-qbar_target)**2
        if not np.isnan(q33_target):
            qbam_33=np.nanquantile(qbam,.33)
            y+=(qbam_33-q33_target)**2 
        return y

    def bam_flowlaw(self,params,obs):
        d_x_area=obs['dA']
        reach_width=obs['w']
        reach_slope=obs['S']
        bam_n=params[0]
        bam_Abar=params[1]
        qbam = ((d_x_area+bam_Abar)**(5/3) * reach_width**(-2/3) * (reach_slope)**(1/2)) / bam_n
        qbam=np.reshape(qbam,(1,len(d_x_area)))
        return qbam

    def hivdi_objfun(self,params,obs,qbar_target,q33_target): 
        q=self.hivdi_flowlaw(params,obs)
        qbar=np.nanmean(q)
        y=(qbar-qbar_target)**2
        if not np.isnan(q33_target):
            q33_alg=np.nanquantile(q,.33)
            y+=(q33_alg-q33_target)**2 
        return y

    def hivdi_flowlaw(self,params,obs):
        d_x_area=obs['dA']
        reach_width=obs['w']
        reach_slope=obs['S']
        hivdi_alpha=params[0]
        hivdi_beta=params[1]
        hivdi_Abar=params[2]
        hivdi_n_inv = hivdi_alpha * ((d_x_area+hivdi_Abar)/reach_width)**hivdi_beta
        qhivdi = ((d_x_area+hivdi_Abar)**(5/3) * reach_width**(-2/3) * (reach_slope)**(1/2)) * hivdi_n_inv
        qhivdi=np.reshape(qhivdi,(1,len(d_x_area)))
        return qhivdi

    def metroman_objfun(self,params,obs,qbar_target,q33_target): 
        q=self.metroman_flowlaw(params,obs)
        qbar=np.nanmean(q)
        y=abs(qbar-qbar_target)
        if not np.isnan(q33_target):
            q33_alg=np.nanquantile(q,.33)
            y+=abs(q33_alg-q33_target)
        return y

    def metroman_flowlaw(self,params,obs):
        d_x_area=obs['dA']
        reach_width=obs['w']
        reach_slope=obs['S']
        metro_ninf=params[0]
        metro_p=params[1]
        metro_Abar=params[2]
        metro_n = metro_ninf * ((d_x_area+metro_Abar) / reach_width)**metro_p
        metro_q = ((d_x_area+metro_Abar)**(5/3) * reach_width**(-2/3) * (reach_slope)**(1/2)) / metro_n
        metro_q=np.reshape(metro_q,(1,len(d_x_area)))
        return metro_q

    def momma_objfun(self,params,obs,qbar_target,q33_target,aux_var): 
        q=self.momma_flowlaw(params,obs,aux_var)
        if np.all(np.isnan(q)): return 1e9
        qbar=np.nanmean(q)
        y=(qbar-qbar_target)**2
        if not np.isnan(q33_target):
            q33_alg=np.nanquantile(q,.33)
            y+=(q33_alg-q33_target)**2 
        B=params[0]
        H=params[1]
        Db=H-B
        if Db<0.2 and Db >= 0.1: yfac=2.
        elif Db < 0.1: yfac=10.
        else: yfac=1.
        y*=yfac
        return y

    def momma_flowlaw(self,params,obs,aux_var):
        reach_height=obs['h']
        reach_width=obs['w']
        reach_slope=obs['S']
        momma_B=params[0]
        momma_H=params[1]
        momma_Save=aux_var
        momma_r = 2
        momma_nb = 0.11 * momma_Save**0.18
        momma_q=np.empty( (obs['nt'],)) 

        if momma_H <= momma_B+0.1:
             momma_q=np.inf
        else:
             for t in range(obs['nt']):
                  log_factor = np.log10((momma_H-momma_B)/(reach_height[t]-momma_B))
                  if reach_height[t] <= momma_H:
                       momma_n = momma_nb*(1+log_factor)
                  else:
                       momma_n = momma_nb*(1-log_factor)
                  momma_q[t] = (((reach_height[t] - momma_B)*(momma_r/(1+momma_r)))**(5/3) *
                       reach_width[t] * reach_slope[t]**(1/2)) / momma_n
             momma_q=np.reshape(momma_q,(1,len(reach_height)))
        return momma_q

    def sad_objfun(self,params,obs,qbar_target,q33_target): 
        qsad=self.sad_flowlaw(params,obs)
        if np.all(np.isnan(qsad)): return 1e9
        qsad_bar=np.nanmean(qsad)
        y=(qsad_bar-qbar_target)**2
        if not np.isnan(q33_target):
            q33_alg=np.nanquantile(qsad,.33)
            y+=(q33_alg-q33_target)**2 
        return y

    def sad_flowlaw(self,params,obs):
        d_x_area=obs['dA']
        reach_width=obs['w']
        reach_slope=obs['S']
        sad_n=params[0]
        sad_Abar=params[1]
        qsad = ((d_x_area+sad_Abar)**(5/3) * reach_width**(-2/3) * (reach_slope)**(1/2)) / sad_n
        qsad=np.reshape(qsad,(1,len(d_x_area)))
        return qsad

    def sic4dvar_objfun(self,params,obs,qbar_target): 
        qsic4dvar=self.sic4dvar_flowlaw(params,obs)
        qsic4dvar_bar=np.nanmean(qsic4dvar)
        y=abs(qsic4dvar_bar-qbar_target)
        return y

    def sic4dvar_flowlaw(self,params,obs):
        d_x_area=obs['dA']
        reach_width=obs['w']
        reach_slope=obs['S']
        sic4dvar_n=params[0]
        sic4dvar_Abar=params[1]
        qsic4dvar = ((d_x_area+sic4dvar_Abar)**(5/3) * reach_width**(-2/3) * (reach_slope)**(1/2)) / sic4dvar_n
        qsic4dvar=np.reshape(qsic4dvar,(1,len(d_x_area)))
        return qsic4dvar

    def flowlaw_mask(self, alg, reach):
        """Per-algorithm observations on which offline can produce Q."""
        key = ('flowlaw_valid_da' if alg in self.DA_FLOW_LAW_ALGORITHMS
               else 'flowlaw_valid')
        return self.obs_dict.get(reach, {}).get(key)

    def flp_fit_target(self, alg, reach):
        """Series the FLP refit should reproduce, or None to fall back.

        Timesteps at which offline will not evaluate the flow laws
        (obs['flowlaw_valid'], see moi.flowlaw_preprocess) are set to NaN, so
        the exported parameters are fitted -- and scored -- only on the
        observations offline actually uses.  FLP_Use_Offline_Mask=False
        restores the full series.
        """
        integ = self.alg_dict[alg][reach].get('integrator', {})
        if integ.get('q_source') != 'rescaled':
            return None
        q = np.array(integ.get('q'), dtype=float).ravel()
        if q.size == 0:
            return None
        keep = self.flowlaw_mask(alg, reach)
        if (self.params_dict.get('FLP_Use_Offline_Mask', True)
                and keep is not None and np.size(keep) == q.size):
            q[~np.asarray(keep, dtype=bool)] = np.nan
        return q

    @staticmethod
    def momma_shape_penalty(params):
        """Keep MOMMA's bankfull depth away from zero, as momma_objfun does."""
        Db = params[1] - params[0]
        if Db < 0.1:
            return 10.
        if Db < 0.2:
            return 2.
        return 1.

    def flp_series_objfun(self, params, obs, flowlaw, q_target, extra=(), penalty=None):
        """Least squares of the flow law against the integrator hydrograph.

        Linear space, deliberately: it is the space the moment-matching
        objective it replaces worked in, so results stay directly comparable
        while we iterate.  The point of the change is conditioning -- fitting
        2-3 parameters to the whole series makes the problem over-determined
        instead of exactly- or under-determined, which is where the moment fit
        lost precision.
        """
        try:
            q = np.asarray(flowlaw(params, obs, *extra), dtype=float).ravel()
        except Exception:
            return 1e12
        if q.size != q_target.size:
            return 1e12
        r = q - q_target
        good = np.isfinite(r)
        if not np.any(good):
            return 1e12
        y = float(np.mean(r[good] ** 2))
        if penalty is not None:
            y *= penalty(params)
        return y

    def calc_integrator_hydrographs(self):
        """Build the integrator hydrograph for every observed reach/algorithm.

        The hydrograph is the reach-scale FLPE hydrograph with its level shifted
        to the integrated mean, q = q_FLPE * (qbar_integrator / qbar_FLPE), so
        the FLPE algorithm's temporal shape survives integration.  Regenerating
        it from the refitted flow-law parameters -- the previous behaviour, kept
        as 'flowlaw' -- discards that shape, because the FLP fit only ever
        constrained two moments of the series.

        ``integrator['q']`` remains on the valid-geometry fitting grid so the
        FLP code keeps its existing shape contract.  When the FLPE input is on
        the complete SWOT record, ``integrator['q_full']`` stores the same
        transform on that full record for the public MOI output.  Geometry
        gaps therefore limit the FLP fit without erasing valid FLPE discharge.

        Reaches this cannot serve keep q_source == 'flowlaw' and are filled in
        by compute_FLPs() from the refitted flow law, as before.
        """
        use_rescale = self.params_dict.get(
            'Integrator_Hydrograph_Method', 'rescale'
        ) == 'rescale'
        n_rescaled = 0
        n_flowlaw = 0

        for alg in self.alg_dict:
            for reach in self.alg_dict[alg]:
                integ = self.alg_dict[alg][reach].setdefault('integrator', {})
                # calc_integrator_hydrographs() may be called more than once in
                # tests or diagnostics.  Never retain a full record from an
                # earlier call that falls back to the flow law this time.
                for key in ('q_full', 'rescale_method', 'rescale_a',
                            'rescale_b', 'rescale_factor',
                            'rescale_failure_reason', 'rescale_input_grid'):
                    integ.pop(key, None)
                integ['q_source'] = 'flowlaw'
                if not use_rescale:
                    integ['rescale_failure_reason'] = 'disabled'
                    continue
                result = self.rescaled_flpe_hydrograph(alg, reach)
                if result is None:
                    n_flowlaw += 1
                    continue
                q_fit, q_full = result
                integ['q'] = q_fit
                if q_full is not None:
                    integ['q_full'] = q_full
                integ['q_source'] = 'rescaled'
                n_rescaled += 1

        if self.VerboseFlag:
            print(f'  {n_rescaled} hydrographs rescaled from FLPE, '
                  f'{n_flowlaw} left to the flow law')

    def rescaled_flpe_hydrograph(self, alg, reach):
        """Return ``(q_fit, q_full)`` after one FLPE transform, or None.

        ``q_fit`` is aligned with the geometry-filtered observations used for
        FLP fitting.  ``q_full`` is aligned with the original SWOT record and
        is what Output writes as the primary MOI hydrograph.  The input must be
        on the full record: a fit-grid-only series cannot prove its timestamp
        alignment or restore the observations removed for missing geometry.
        """
        if reach not in self.basin_dict['reach_ids']:
            return None
        obs = self.obs_dict.get(reach)
        if not obs:
            return None
        nt_fit = int(obs['nt'])
        if nt_fit < 0:
            return None

        reach_data = self.alg_dict[alg][reach]
        integ = reach_data.setdefault('integrator', {})

        # get_pre_mean_q() substitutes the SoS prior into reach_data['qbar']
        # when the algorithm produced nothing.  Rescaling by that is meaningless
        # -- the numerator would be an all-NaN placeholder anyway.
        if reach_data.get('qbar_source') != 'FLPE':
            integ['rescale_failure_reason'] = 'no_flpe_series'
            return None

        qbar_int = integ.get('qbar', np.nan)
        if not np.isfinite(qbar_int):
            integ['rescale_failure_reason'] = 'invalid_integrated_qbar'
            return None

        q_raw = np.asarray(reach_data.get('q', np.nan), dtype=float).ravel()
        delete_idx = np.asarray(
            obs.get('iDelete', (np.array([], dtype=int),))[0], dtype=int
        ).ravel()
        nt_full = int(obs.get('nt_full', nt_fit + delete_idx.size))
        if nt_full < nt_fit:
            integ['rescale_failure_reason'] = 'invalid_time_grid'
            return None

        # Real FLPE files are on the complete SWOT record.  A fit-grid-only
        # series is rejected even when its length equals nt_fit: without FLPE
        # timestamps there is no safe way to infer alignment or restore the
        # deleted observations.  Never silently pad or truncate it.
        if q_raw.size != nt_full:
            integ['rescale_failure_reason'] = 'length_mismatch'
            return None
        q_scale = q_raw
        integ['rescale_input_grid'] = 'full_record'

        if (delete_idx.size != nt_full - nt_fit
                or np.any(delete_idx < 0)
                or np.any(delete_idx >= nt_full)
                or np.unique(delete_idx).size != delete_idx.size):
            integ['rescale_failure_reason'] = 'invalid_geometry_index_map'
            return None

        if not np.any(np.isfinite(q_scale)):
            integ['rescale_failure_reason'] = 'no_finite_flpe_q'
            return None

        # The public hydrograph must match the integrated mean on its public,
        # full time axis.  Scaling the geometry subset and later restoring fill
        # values is the bug that removed otherwise valid FLPE observations.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            qbar_flpe = np.nanmean(q_scale)
        if not (np.isfinite(qbar_flpe) and qbar_flpe > 0.):
            integ['rescale_failure_reason'] = 'invalid_flpe_mean'
            return None

        # The rescale factor is deliberately not clamped.  A wild factor is a
        # real disagreement between FLPE and the integrator, and it should show
        # up in flp_fit_nrmse rather than be silently absorbed.
        factor = qbar_int / qbar_flpe
        q_scaled = None

        method = self.params_dict.get('Rescale_Transform', 'mean')
        if method == 'powerlaw':
            # A single multiplicative shift matches the mean exactly and leaves
            # the spread untouched, so it cannot correct an FLPE hydrograph
            # whose variability disagrees with the integrator.  q' = a*q**b
            # spends one shape parameter to honour q33 as well.  When the two
            # targets admit no solution in range, fall back rather than force
            # one -- a forced fit is a silently wrong hydrograph.
            q33_int = integ.get('q33', np.nan)
            solved = flp_fit.powerlaw_rescale(q_scale, qbar_int, q33_int)
            if solved is not None:
                a, b = solved
                with np.errstate(all='ignore'):
                    candidate = a * np.power(q_scale, b)
                if np.any(np.isfinite(candidate)):
                    q_scaled = candidate
                    integ['rescale_method'] = 'powerlaw'
                    integ['rescale_a'] = float(a)
                    integ['rescale_b'] = float(b)

        # A failed power-law solve deliberately falls back to the established
        # mean transform, but still applies it to the full record once.
        if q_scaled is None:
            q_scaled = q_scale * factor
            integ['rescale_method'] = 'mean'
            integ['rescale_a'] = float(factor)
            integ['rescale_b'] = 1.0

        integ['rescale_factor'] = float(factor)
        integ['rescale_failure_reason'] = 'none'

        # Derive the fit-grid target from the already-transformed full record.
        # Never calculate a second factor on the subset.
        q_fit = np.delete(q_scaled, delete_idx)
        if q_fit.size != nt_fit:
            integ['rescale_failure_reason'] = 'invalid_geometry_index_map'
            return None
        return (flp_fit.as_row(q_fit, nt_fit),
                flp_fit.as_row(q_scaled, nt_full))

    def integrator_hydrograph(self, alg, reach, q_flowlaw):
        """Hydrograph to keep for one reach/algorithm after the FLP refit."""
        integ = self.alg_dict[alg][reach].get('integrator', {})
        if integ.get('q_source') == 'rescaled':
            return integ['q']
        return q_flowlaw

    # ------------------------------------------------------------------
    # Flow-law parameter refit
    #
    # One code path for all six algorithms, replacing six near-identical
    # copies of the same loop.  The copies had drifted: busboi and momma
    # wrapped the solve in try/except and checked res.success, while hivdi,
    # metroman, sad and sic4dvar used res.x unconditionally -- so on those
    # four a stalled or failed optimiser exported its parameters as though
    # they were a converged fit, with nothing downstream able to tell.
    # ------------------------------------------------------------------

    FLP_ALGORITHMS = ('busboi', 'hivdi', 'metroman', 'momma', 'sad', 'sic4dvar')

    # Flow laws driven by d_x_area; MOMMA uses stage instead.
    DA_FLOW_LAW_ALGORITHMS = ('busboi', 'hivdi', 'metroman', 'sad', 'sic4dvar')
    # Must match Input.GEOMETRY_DA_NOT_INCREASING.
    GEOMETRY_DA_NOT_INCREASING = 'dA_not_increasing_with_wse'

    # Output key names for each algorithm's parameter vector, in the order the
    # corresponding *_flowlaw method expects them.
    FLP_PARAM_KEYS = {
        'busboi': ('n', 'a0'),
        'hivdi': ('alpha', 'beta', 'Abar'),
        'metroman': ('na', 'x1', 'a0'),
        'momma': ('B', 'H'),
        'sad': ('n', 'a0'),
        'sic4dvar': ('n', 'a0'),
    }

    def _flp_prior_mean(self, alg, reach, key, default=np.nan):
        """Reach-scale FLPE value for one parameter, as a plain float."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                value = float(np.nanmean(self.alg_dict[alg][reach].get(key, np.nan)))
            except Exception:
                return default
        return value if np.isfinite(value) else default

    @staticmethod
    def _prior_or(value, default, lower=-np.inf, upper=np.inf):
        """``value`` if it is finite and inside [lower, upper], else ``default``."""
        if np.isfinite(value) and lower <= value <= upper:
            return float(value)
        return float(default)

    @staticmethod
    def _sic4dvar_priors(n_file, a0_file):
        """Manning n and A0 priors from a SIC4DVar output file.

        With ``tmp_write_to_A0_and_n = True`` (SIC4DVar main, run_algo5 off)
        the file's ``n`` holds the Strickler coefficient K and ``A0`` holds a
        bed elevation (Kmi_acc / Zb_acc).  Manning n is 1/K; a bed elevation is
        not a cross-sectional area, so there is no A0 prior.  A value already
        in the Manning range (<= 1) is taken as n unchanged.
        """
        if np.isfinite(n_file) and n_file > 1.:
            n_prior = 1. / n_file
        elif np.isfinite(n_file) and n_file > 0.:
            n_prior = n_file
        else:
            n_prior = np.nan
        return n_prior, np.nan

    def _flp_reach_spec(self, alg, reach):
        """Bounds, priors and flow law for one reach/algorithm, or None.

        None means this reach is not an FLP fitting candidate -- it is outside
        the basin or has no usable geometry.  An observed non-candidate still
        gets an explicit masked output record, but is reported separately from
        reaches for which a fit was attempted.  Every reach that gets a spec
        gets a fit result, even if that result is "could not be fitted".
        """
        try:
            datagood = (self.obs_dict[reach]['nt'] > 0
                        and self.obs_dict[reach]['dA'].size > 0)
        except Exception:
            datagood = False
        if reach not in self.basin_dict['reach_ids'] or not datagood:
            return None

        obs = self.obs_dict[reach]
        integ = self.alg_dict[alg][reach].setdefault('integrator', {})
        qbar = integ.get('qbar', np.nan)
        q33 = integ.get('q33', np.nan)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                # offline only evaluates the BAM-type laws when Abar > 0 and
                # Abar + dA >= 0, so MOI must not export anything below that.
                # obs['dA'] is NaN where offline drops the observation, so an
                # extreme dA that offline never uses cannot move this bound.
                a0_min = max(1., -float(np.nanmin(obs['dA'])) + 1.)
            except Exception:
                a0_min = 1.
            if not np.isfinite(a0_min):
                a0_min = 1.

        if alg == 'busboi':
            n0 = self._flp_prior_mean(alg, reach, 'n')
            a00 = self._flp_prior_mean(alg, reach, 'a0')
            init = (self._prior_or(n0, 0.03, 0.001),
                    self._prior_or(a00, a0_min + 10., a0_min))
            return dict(
                flowlaw=self.bam_flowlaw, moment_objfun=self.bam_objfun,
                moment_args=(obs, qbar, q33),
                bounds=((0.001, np.inf), (a0_min, np.inf)),
                init=init, priors={'a0': a00}, extra=(), penalty=None,
                a0_min=a0_min, save=None,
            )

        if alg == 'hivdi':
            alpha0 = self._flp_prior_mean(alg, reach, 'alpha')
            beta0 = self._flp_prior_mean(alg, reach, 'beta')
            a00 = self._flp_prior_mean(alg, reach, 'a0')
            init = (self._prior_or(alpha0, 33.3, 0.001),
                    self._prior_or(beta0, 1.0, -1e1, 1e1),
                    self._prior_or(a00, a0_min + 10., a0_min))
            return dict(
                flowlaw=self.hivdi_flowlaw, moment_objfun=self.hivdi_objfun,
                moment_args=(obs, qbar, q33),
                bounds=((0.001, np.inf), (-1e1, 1e1), (a0_min, np.inf)),
                init=init, priors={'a0': a00, 'beta': beta0}, extra=(),
                penalty=None, a0_min=a0_min, save=None,
            )

        if alg == 'metroman':
            na0 = self._flp_prior_mean(alg, reach, 'na')
            x10 = self._flp_prior_mean(alg, reach, 'x1')
            a00 = self._flp_prior_mean(alg, reach, 'a0')
            init = (self._prior_or(na0, 0.03, 0.001),
                    self._prior_or(x10, -1., -1e1, 1e1),
                    self._prior_or(a00, a0_min + 10., a0_min))
            return dict(
                flowlaw=self.metroman_flowlaw,
                moment_objfun=self.metroman_objfun,
                moment_args=(obs, qbar, q33),
                bounds=((0.001, np.inf), (-1e1, 1e1), (a0_min, np.inf)),
                init=init, priors={'a0': a00, 'x1': x10}, extra=(),
                penalty=None, a0_min=a0_min, save=None,
            )

        if alg == 'momma':
            B0 = self._flp_prior_mean(alg, reach, 'B')
            H0 = self._flp_prior_mean(alg, reach, 'H')
            # B and H are absolute stages and may be negative; see
            # flp_fit.momma_param_bounds for the constraints actually imposed.
            bounds = flp_fit.momma_param_bounds(obs['h'])
            b_max = bounds[0][1]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                min_h_obs = float(np.nanmin(np.asarray(obs['h'], dtype=float)))
            init = (B0, H0) if np.isfinite(B0) else (b_max - 1.0, b_max + 1.0)
            if np.isfinite(init[0]) and min_h_obs - init[0] > 10.:
                init = (min_h_obs - 10., min_h_obs)
            save = self.alg_dict['momma'][reach].get('Save', np.nan)
            try:
                save = float(save)
            except Exception:
                save = np.nan
            if not np.isfinite(save):
                save = 20e-5
            return dict(
                flowlaw=self.momma_flowlaw, moment_objfun=self.momma_objfun,
                moment_args=(obs, qbar, q33, save),
                bounds=bounds,
                init=init, priors={'B': B0, 'H': H0}, extra=(save,),
                penalty=self.momma_shape_penalty, a0_min=None, save=save,
            )

        if alg in ('sad', 'sic4dvar'):
            n0 = self._flp_prior_mean(alg, reach, 'n')
            a00 = self._flp_prior_mean(alg, reach, 'a0')
            if alg == 'sic4dvar':
                n0, a00 = self._sic4dvar_priors(n0, a00)
            n_hi = 10. if alg == 'sic4dvar' else np.inf
            # Each parameter falls back on its own: SIC4DVar has no A0 prior
            # at all, and a finite n must not drag a NaN A0 into the export.
            init = (self._prior_or(n0, 0.03, 0.001, n_hi),
                    self._prior_or(a00, a0_min + 10., a0_min))
            flowlaw = (self.sic4dvar_flowlaw if alg == 'sic4dvar'
                       else self.sad_flowlaw)
            if alg == 'sic4dvar':
                moment_objfun, moment_args = self.sic4dvar_objfun, (obs, qbar)
            else:
                moment_objfun, moment_args = self.sad_objfun, (obs, qbar, q33)
            return dict(
                flowlaw=flowlaw, moment_objfun=moment_objfun,
                moment_args=moment_args,
                bounds=((0.001, n_hi), (a0_min, np.inf)),
                init=init, priors={'a0': a00}, extra=(), penalty=None,
                a0_min=a0_min, save=None,
            )

        return None

    def _legacy_flp_fit(self, alg, reach, spec, target):
        """Single-start bounded local solve -- the pre-VarPro code path.

        Kept so one build can reproduce the old optimiser for comparison, with
        one deliberate difference: a solve that fails or raises now falls back
        to the FLPE prior and says so, instead of exporting whatever the
        optimiser last held.  That was a bug on four of the six algorithms, not
        a behaviour worth reproducing faithfully.
        """
        obs = self.obs_dict[reach]
        use_series = (
            target is not None
            and self.params_dict.get('FLP_Fit_Method', 'series') == 'series'
        )
        if use_series:
            objfun = self.flp_series_objfun
            objargs = (obs, spec['flowlaw'], target, spec['extra'],
                       spec['penalty'])
        else:
            objfun = spec['moment_objfun']
            objargs = spec['moment_args']

        status = flp_fit.FIT_GOOD
        params = spec['init']
        try:
            res = optimize.minimize(fun=objfun, x0=spec['init'], args=objargs,
                                    bounds=spec['bounds'])
            if getattr(res, 'success', False):
                params = tuple(float(v) for v in res.x)
            else:
                status = flp_fit.FIT_FALLBACK_PRIOR
        except Exception:
            status = flp_fit.FIT_FAILED

        reference = target if target is not None else np.full(
            int(obs.get('nt', 0) or 0), np.nan)
        n_valid = int(np.sum(np.isfinite(np.asarray(reference, dtype=float))))
        return flp_fit._outcome_from_params(
            params, status, spec['flowlaw'], obs, np.asarray(reference,
            dtype=float).ravel(), spec['bounds'], spec['extra'], n_valid, 0,
            np.nan, 'legacy',
        )

    def _fit_one_flp(self, alg, reach, spec, settings):
        """Fit one reach with whichever optimiser the run selected."""
        target = self.flp_fit_target(alg, reach)

        if (settings['optimizer'] == 'legacy'
                or target is None
                or self.params_dict.get('FLP_Fit_Method', 'series') != 'series'):
            outcome = self._legacy_flp_fit(alg, reach, spec, target)
            if target is None:
                outcome.status = (
                    flp_fit.FIT_NO_SERIES
                    if outcome.status == flp_fit.FIT_GOOD else outcome.status
                )
            return outcome

        return flp_fit.fit_flow_law(
            alg=alg, obs=self.obs_dict[reach], target=target,
            priors=spec['priors'], param_bounds=spec['bounds'],
            flowlaw=spec['flowlaw'], fallback_params=spec['init'],
            a0_min=spec['a0_min'], save=spec['save'], extra=spec['extra'],
            space=settings['space'], loss=settings['loss'],
            weight_mode=settings['weight_mode'],
            grid_points=settings['grid_points'],
            exponent_points=settings['exponent_points'],
            refine=settings['refine'], penalty=spec['penalty'],
            min_obs=settings['min_obs'],
        )

    def _store_flp_result(self, alg, reach, spec, outcome):
        """Write parameters, hydrograph and fit diagnostics for one reach.

        The fitted parameters are always kept as flp_candidate_*; the plain
        parameter keys (what Output, offline and SWORD read) are NaN when
        flp_fit.export_decision masks the fit under FLP_Export_Policy.
        """
        integ = self.alg_dict[alg][reach].setdefault('integrator', {})
        obs = self.obs_dict[reach]

        keys = self.FLP_PARAM_KEYS[alg]
        for key, value in zip(keys, outcome.params):
            integ['flp_candidate_' + key] = value
        if alg == 'momma':
            integ['Save'] = spec['save']

        # _safe_flowlaw ravels, because that is what the cost functions want.
        # What gets STORED has to be (1, nt): Output.write_output re-inserts the
        # dropped timesteps with np.insert(..., axis=1) and a 1-D array makes
        # that raise AxisError, losing the output file for the whole basin.
        nt_valid = int(obs.get('nt', 1) or 1)
        q_flowlaw = flp_fit.as_row(
            flp_fit._safe_flowlaw(
                spec['flowlaw'], outcome.params, obs, spec['extra']),
            nt_valid)
        target = self.flp_fit_target(alg, reach)
        integ['q'] = flp_fit.as_row(
            self.integrator_hydrograph(alg, reach, q_flowlaw), nt_valid)
        integ.update(flp_fit.shape_diagnostics(q_flowlaw, target))
        outcome.status = flp_fit.classify_fit_quality(
            outcome.status, integ, outcome.param_at_bound)

        integ['geometry_status'] = obs.get('geometry_status', '')
        integ['width_source'] = obs.get('width_source', '')
        integ['corr_wse_dA'] = obs.get('corr_wse_dA', np.nan)
        if (alg in self.DA_FLOW_LAW_ALGORITHMS
                and obs.get('geometry_status') == self.GEOMETRY_DA_NOT_INCREASING):
            outcome.status = flp_fit.FIT_INVALID_GEOMETRY

        # Only exported parameters reach offline and SWORD; a masked reach
        # exports NaN (offline then produces no discharge) while the fitted
        # candidate parameters and series stay available for diagnosis.
        reason = flp_fit.export_decision(
            outcome.status, outcome.params, q_flowlaw, integ,
            self.params_dict.get('FLP_Export_Policy',
                                 flp_fit.DEFAULT_EXPORT_POLICY))
        exported = reason == flp_fit.EXPORT_REASON_NONE
        integ['flp_exported'] = int(exported)
        integ['flp_export_reason'] = reason
        for key, value in zip(keys, outcome.params):
            integ[key] = value if exported else np.nan
        integ['q_flowlaw_candidate'] = q_flowlaw
        integ['q_flowlaw'] = (q_flowlaw if exported
                              else np.full_like(q_flowlaw, np.nan))
        valid_mask = self.flowlaw_mask(alg, reach)
        integ['flowlaw_valid_obs'] = int(np.sum(np.asarray(
            [] if valid_mask is None else valid_mask, dtype=bool)))

        integ['flp_fit_nrmse'] = outcome.nrmse_lin
        integ['flp_fit_nrmse_log'] = outcome.nrmse_log
        integ['flp_fit_status'] = outcome.status
        integ['flp_fit_status_code'] = flp_fit.FIT_STATUS_CODE.get(
            outcome.status, -1)
        integ['flp_param_at_bound'] = outcome.param_at_bound
        integ['flp_n_valid_obs'] = outcome.n_valid_obs
        integ['flp_grid_evals'] = outcome.n_grid_evals
        integ['flp_fit_method'] = outcome.method
        integ['dA_valid_frac'] = flp_fit.da_valid_fraction(obs)
        # Provenance the solve already tracked but never wrote out, so a
        # consumer could not tell a real FLPE estimate from a prior fallback.
        integ['qbar_source'] = self.alg_dict[alg][reach].get('qbar_source', '')
        integ['q33_source'] = self.alg_dict[alg][reach].get('q33_source', '')

    def _store_unavailable_flp(
            self, alg, reach, status=flp_fit.FIT_NO_SERIES,
            reason=flp_fit.EXPORT_REASON_NO_GEOMETRY,
            candidate_params=None):
        """Store an explicitly masked FLP result without touching full Q(t).

        The primary rescaled FLPE hydrograph is intentionally left untouched.
        Explicitly masking the flow-law export lets the serial SWORD finalizer
        distinguish an expected unavailable result from an unexplained missing
        parameter.  This also clears candidate parameters from an earlier call
        so a reused Integrate object cannot leak a stale fit.
        """
        obs = self.obs_dict[reach]
        integ = self.alg_dict[alg][reach].setdefault('integrator', {})
        nt_fit = max(int(obs.get('nt', 0)), 0)
        missing = np.full((1, nt_fit), np.nan)

        for key in list(integ):
            if key.startswith('flp_candidate_'):
                integ.pop(key)
        for key in self.FLP_PARAM_KEYS[alg]:
            integ[key] = np.nan
        if candidate_params is not None:
            for key, value in zip(self.FLP_PARAM_KEYS[alg], candidate_params):
                integ['flp_candidate_' + key] = value
        if alg == 'momma':
            integ.setdefault('Save', np.nan)

        # A rescaled q/q_full pair is independent of geometry and survives.
        # A flow-law fallback has no usable series when its FLP is unavailable.
        if integ.get('q_source') != 'rescaled':
            integ['q'] = missing.copy()

        integ['q_flowlaw_candidate'] = missing.copy()
        integ['q_flowlaw'] = missing.copy()
        integ.update(flp_fit.shape_diagnostics(missing, None))
        integ['flowlaw_valid_obs'] = int(np.sum(np.asarray(
            self.flowlaw_mask(alg, reach)
            if self.flowlaw_mask(alg, reach) is not None else [],
            dtype=bool)))

        integ['flp_fit_nrmse'] = np.nan
        integ['flp_fit_nrmse_log'] = np.nan
        integ['flp_fit_status'] = status
        integ['flp_fit_status_code'] = flp_fit.FIT_STATUS_CODE[status]
        integ['flp_param_at_bound'] = 0
        integ['flp_n_valid_obs'] = 0
        integ['flp_grid_evals'] = 0
        integ['flp_fit_method'] = 'none'
        integ['dA_valid_frac'] = flp_fit.da_valid_fraction(obs)
        integ['flp_exported'] = 0
        integ['flp_export_reason'] = reason
        integ['geometry_status'] = obs.get('geometry_status', '')
        integ['width_source'] = obs.get('width_source', '')
        integ['corr_wse_dA'] = obs.get('corr_wse_dA', np.nan)
        integ['qbar_source'] = self.alg_dict[alg][reach].get('qbar_source', '')
        integ['q33_source'] = self.alg_dict[alg][reach].get('q33_source', '')

    def _count_export(self, alg, reach, status):
        """Per-algorithm coverage: what was fitted, exported and masked."""
        integ = self.alg_dict[alg][reach]['integrator']
        export = self.flp_export_report.setdefault(alg, {
            'candidates': 0, 'exported': 0, 'poor_but_exported': 0,
            'exported_valid_obs': 0, 'masked': {}})
        export['candidates'] += 1
        if integ['flp_exported']:
            export['exported'] += 1
            export['exported_valid_obs'] += integ['flowlaw_valid_obs']
            if status == flp_fit.FIT_POOR:
                export['poor_but_exported'] += 1
        else:
            reason = integ['flp_export_reason']
            export['masked'][reason] = export['masked'].get(reason, 0) + 1

    def _count_flp_unavailable(self, alg, reason):
        """Observed reaches that were not candidates for an FLP fit."""
        counts = self.flp_unavailable_report.setdefault(alg, {})
        counts[reason] = counts.get(reason, 0) + 1

    def compute_FLPs(self):
        settings = {
            'optimizer': self.params_dict.get('FLP_Optimizer', 'varpro'),
            'space': self.params_dict.get('FLP_Fit_Space', 'linear'),
            'loss': self.params_dict.get('FLP_Fit_Loss', 'l2'),
            'weight_mode': self.params_dict.get('FLP_Fit_Weighting', 'none'),
            'grid_points': int(self.params_dict.get('FLP_Grid_Points', 48)),
            'exponent_points': int(
                self.params_dict.get('FLP_Exponent_Points', 17)),
            'refine': bool(self.params_dict.get('FLP_Local_Refine', True)),
            'min_obs': int(
                self.params_dict.get('FLP_Min_Valid_Obs',
                                     flp_fit.MIN_VALID_OBS)),
        }

        self.flp_fit_report = {}
        self.flp_export_report = {}
        self.flp_unavailable_report = {}

        for alg in self.FLP_ALGORITHMS:
            if alg not in self.alg_dict:
                continue
            if self.VerboseFlag:
                print('CALCULATING %s FLPs' % alg)
            counts = {}
            for reach in self.alg_dict[alg]:
                spec = self._flp_reach_spec(alg, reach)
                if spec is None:
                    # Reaches outside this observed basin are not candidates.
                    # An observed reach with zero usable geometry is a real,
                    # explicitly masked FLP result; its full FLPE Q(t) remains
                    # available independently in integrator['q_full'].
                    if (reach in self.basin_dict['reach_ids']
                            and reach in self.obs_dict):
                        self._store_unavailable_flp(alg, reach)
                        self._count_flp_unavailable(
                            alg, flp_fit.EXPORT_REASON_NO_GEOMETRY)
                    continue
                try:
                    outcome = self._fit_one_flp(alg, reach, spec, settings)
                except Exception as exc:
                    # A single reach must never be able to take down a basin.
                    outcome = flp_fit._outcome_from_params(
                        spec['init'], flp_fit.FIT_FAILED, spec['flowlaw'],
                        self.obs_dict[reach], np.array([]), spec['bounds'],
                        spec['extra'], 0, 0, np.nan, 'error')
                    if self.VerboseFlag:
                        print('    %s %s: fit failed (%s)' % (alg, reach, exc))
                try:
                    self._store_flp_result(alg, reach, spec, outcome)
                except Exception as exc:
                    if self.VerboseFlag:
                        print('    %s %s: store failed (%s)' % (alg, reach, exc))
                    self._store_unavailable_flp(
                        alg, reach, status=flp_fit.FIT_FAILED,
                        reason=flp_fit.EXPORT_REASON_FIT_FAILED,
                        candidate_params=outcome.params)
                    counts[flp_fit.FIT_FAILED] = (
                        counts.get(flp_fit.FIT_FAILED, 0) + 1)
                    self._count_export(alg, reach, flp_fit.FIT_FAILED)
                    continue
                counts[outcome.status] = counts.get(outcome.status, 0) + 1
                self._count_export(alg, reach, outcome.status)
            self.flp_fit_report[alg] = counts
            if self.VerboseFlag and counts:
                print('    ' + ', '.join(
                    '%s=%d' % (k, v) for k, v in sorted(counts.items())))

        # Output.py expects (1, nt) on the valid-timestep grid for every reach.
        # Always write the normalised array back.  The previous version only
        # assigned inside the "shape is wrong" branch, so a 1-D array of the
        # right length was normalised for the comparison and then left 1-D in
        # the dict -- which is exactly how the AxisError in write_output got in.
        repairs = 0
        for alg in self.alg_dict:
            for reach in self.basin_dict['reach_ids_all']:
                if reach in self.obs_dict and 'integrator' in self.alg_dict[alg].get(reach, {}):
                    expected_nt = self.obs_dict[reach].get('nt', 1)
                    if expected_nt < 0: expected_nt = 1

                    integ = self.alg_dict[alg][reach]['integrator']
                    q_arr = integ.get('q')
                    if q_arr is None:
                        continue

                    if np.size(q_arr) != expected_nt:
                        # Truncating or padding a hydrograph is a repair, not a
                        # detail: count it so a global run can see it happened.
                        repairs += 1
                        if self.VerboseFlag:
                            print('    %s %s: hydrograph had %d values, '
                                  'expected %d' % (alg, reach, np.size(q_arr),
                                                   expected_nt))
                    integ['q'] = flp_fit.as_row(q_arr, expected_nt)

        self.flp_hydrograph_repairs = repairs
        if self.VerboseFlag and repairs:
            print('  %d hydrographs repaired to the expected length' % repairs)

    def build_soft_sfoi_system(self, n, Qbar, sigQ, facc, u_conversion):
        """Build sparse paper-style SFOI system.

        Name retained for backward compatibility with older Integrate.py calls.
        Internally this now builds the rebuilt statistical model, not the old
        Huber/strict-mass stack.
        """
        prefix_len = int(self.params_dict.get('Runoff_Region_Prefix_Length', 6))
        problem = build_sparse_sfoi_problem(
            reach_ids=self.basin_dict['reach_ids_all'],
            sword_dict=self.sword_dict,
            junctions=self.junctions,
            Qbar=Qbar,
            sigQ=sigQ,
            facc=facc,
            u_conversion=u_conversion,
            params_dict=self.params_dict,
            prefix_len=prefix_len,
        )
        if self.VerboseFlag:
            current_basin = str(self.basin_dict['reach_ids_all'][0])[:4] if self.basin_dict['reach_ids_all'] else 'the'
            print(f"      [Topology] Divided {current_basin} basin into {problem['K_regions']} runoff regions using reach_id prefix length {prefix_len}.")
            print(f"      [SFOI] Observation rows={problem['A_obs'].shape[0]}, variables={problem['A_obs'].shape[1]}, dependent mass rows={problem['A_eq'].shape[0]}, Mike-style rows={problem['A_sfoi'].shape[0]}")
        return problem

    def build_mass_diagnostics(self, n, u_conversion):
        """Build static dependent-reach mass diagnostics using the rebuilt model."""
        facc = np.zeros(n, dtype=float)
        for i, reach in enumerate(self.basin_dict['reach_ids_all']):
            try:
                k = np.argwhere(self.sword_dict['reach_id'] == np.int64(reach))[0, 0]
                facc[i] = self.pull_sword_attributes_for_reach(k)['facc']
            except Exception:
                facc[i] = 0.0
        dummy_Q = np.maximum(facc * u_conversion * 315.36, 1.0)
        dummy_sig = np.maximum(dummy_Q * self.params_dict.get('FLPE_Uncertainty', 0.6), 10.0)
        return self.build_soft_sfoi_system(n, dummy_Q, dummy_sig, facc, u_conversion)

    def compute_mass_conservation_metrics(self, x_hat, diag, qmin_local=5.0):
        """Return normalized mass residuals for dependent reaches.

        Independent/source reaches do not have mass equations in the rebuilt
        statistical model, so they are reported as 0.0 in this diagnostic.
        """
        n = diag['n_reaches']
        x_hat = np.asarray(x_hat).ravel()
        Qintegrator = x_hat[:n]

        eps_local = np.zeros(n, dtype=float)
        if diag['A_eq'].shape[0] > 0:
            mass_resid = np.asarray(diag['A_eq'] @ x_hat - diag['b_eq']).ravel()
            eq_idx = np.asarray(diag['eq_reach_indices'], dtype=int)
            denom = np.maximum(np.abs(Qintegrator[eq_idx]), qmin_local)
            eps_local[eq_idx] = np.abs(mass_resid / denom)

        reach_list = [str(r) for r in self.basin_dict['reach_ids_all']]
        return {reach_list[i]: float(eps_local[i]) for i in range(n)}



    def integrate(self):
          """Integrate reach-level FLPE data. (Main Runner)"""
          # if self.VerboseFlag: print('creating junction list')
          self.CreateJunctionList()       

          FlowLevels = ['Mean', 'q33'] 
          m = len(self.junctions)
          for i, junction in enumerate(self.junctions): junction['row_num'] = i    
          n = len(self.basin_dict['reach_ids_all'])
          
          u_conversion = 1000.0 / (365.25 * 24 * 3600)
          self.mass_diag_static = self.build_mass_diagnostics(n, u_conversion)

          if self.VerboseFlag:
              print(f'Number of junctions = {m}, Number of reaches = {n}')

          for FlowLevel in FlowLevels:
              if self.VerboseFlag:
                  print(f'\nRunning flow level {FlowLevel}')
              residuals = {} 
              for alg in self.alg_dict: residuals[alg] = np.full((n,), np.nan)
              
              n_outer_driver = self.params_dict.get('niter', 1) if self.params_dict.get('use_driver_residual_iterations', False) else 1
              for i in range(n_outer_driver):
                  if self.VerboseFlag:
                      print(f'  Running driver iteration {i+1} / {n_outer_driver}')
                  residuals = self.integrator_optimization_calcs(m, n, FlowLevel, residuals)

          if self.VerboseFlag:
              print('Calculating integrator hydrographs')
          self.calc_integrator_hydrographs()

          if self.params_dict.get('quit_before_flpe', False):
              sys.exit('done with integration... exiting')

          if self.VerboseFlag:
              print('Computing all FLPs (Final Parameter Estimation)')
          self.compute_FLPs()

          self.print_run_report()

    def run_report(self):
          """Machine-readable summary of everything that went wrong this run.

          Assembled from the topology pre-check, the solver convergence log and
          the per-algorithm FLP fit statuses.  A global run needs one place to
          look to answer "which basins should I not trust", and it needs that
          answer even when the run itself succeeded.
          """
          unconverged = list(getattr(self, 'unconverged_solves', []))
          fit_report = getattr(self, 'flp_fit_report', {})
          n_unconverged = len(unconverged)
          flp = {
              alg: dict(counts)
              for alg, counts in sorted(fit_report.items())
          }
          n_not_good = sum(
              count
              for counts in fit_report.values()
              for status, count in counts.items()
              if status != flp_fit.FIT_GOOD
          )
          return {
              'topology': dict(getattr(self, 'topology_report', {})),
              'unconverged_solves': unconverged,
              'n_unconverged_solves': n_unconverged,
              'flp_fit_status_counts': flp,
              'flp_unavailable': {
                  alg: dict(counts) for alg, counts in sorted(
                      getattr(self, 'flp_unavailable_report', {}).items())},
              'n_flp_fits_not_good': n_not_good,
              'n_hydrograph_repairs': int(
                  getattr(self, 'flp_hydrograph_repairs', 0)),
              'flp_export_coverage': {
                  alg: dict(cov) for alg, cov in sorted(
                      getattr(self, 'flp_export_report', {}).items())},
          }

    def print_run_report(self):
          report = self.run_report()
          topo = report['topology']
          print('\n--- MOI run report ---')
          if topo:
              print('  topology: %d reaches / %d junctions; '
                    'bifurcating=%d dangling=%d isolated=%d missing_sword=%d'
                    % (topo.get('n_reaches', 0), topo.get('n_junctions', 0),
                       len(topo.get('bifurcating_reaches', [])),
                       len(topo.get('dangling_reaches', [])),
                       len(topo.get('isolated_reaches', [])),
                       len(topo.get('missing_from_sword', []))))
          print('  unconverged solver runs: %d' % report['n_unconverged_solves'])
          print('  hydrographs repaired to length: %d'
                % report['n_hydrograph_repairs'])
          for alg, counts in report['flp_fit_status_counts'].items():
              if counts:
                  print('  FLP %-9s %s' % (
                      alg,
                      ', '.join('%s=%d' % kv for kv in sorted(counts.items()))))
          for alg, counts in report['flp_unavailable'].items():
              if counts:
                  print('  FLP unavailable %-9s %s' % (
                      alg,
                      ', '.join('%s=%d' % kv for kv in sorted(counts.items()))))
          print('  FLP fits not marked good: %d' % report['n_flp_fits_not_good'])
          for alg, cov in report['flp_export_coverage'].items():
              masked = ', '.join('%s=%d' % kv for kv in sorted(cov['masked'].items()))
              print('  export %-9s candidates=%d exported=%d '
                    'poor_but_exported=%d valid_obs=%d masked: %s' % (
                        alg, cov['candidates'], cov['exported'],
                        cov['poor_but_exported'], cov['exported_valid_obs'],
                        masked or 'none'))
          print('--- end run report ---\n')
