BAND_FEATURES = ['band_0_1000', 'band_1000_2000', 'band_2000_3000', 'band_3000_4000', 'band_4000_5000', 'band_5000_6000']
FEATURES = ['rms', 'crest_factor', 'kurtosis', *BAND_FEATURES]
CLASS_NAMES = {'normal': 'Normal bearing', 'ball': 'Ball fault', 'inner_race': 'Inner-race fault', 'outer_race': 'Outer-race fault'}
