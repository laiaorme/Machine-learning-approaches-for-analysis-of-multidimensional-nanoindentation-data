import pandas as pd

# ============================================================
# USER PARAMETERS
# ============================================================

# Input file exported from FemtoTools
txt_file = 'Results_2025-03-11,13h03m03s.txt'

# Map identification
map_name = 'mapE'

# Array number to extract
array = 17


# Sample Poisson's ratio
poisson = 0.3

# Diamond indenter properties
indenter_poisson = 0.07
indenter_modulus = 1_140_000  # MPa (1140 GPa)

# Output file
output_file = f'slice_{map_name}.txt'


# ============================================================
# 1. LOAD DATA
# ============================================================

# Read the tab-separated FemtoTools results file
df = pd.read_csv(txt_file, sep='\t')

# Remove leading/trailing spaces from column names
df.columns = df.columns.str.strip()

print(f'Total measurements loaded: {len(df)}')


# ============================================================
# 2. EXTRACT ARRAY AND TEST NUMBERS
# ============================================================

# Example identifier: "2025-02-17, 16:01:20, 17/25"
# Array number: 17
# Test number: 25

df['array_test'] = (
    df['Identifier/Index']
    .str.split(',')
    .str[-1]
    .str.strip()
)

df[['array_num', 'test_num']] = (
    df['array_test']
    .str.split('/', expand=True)
    .astype(int)
)


# ============================================================
# 3. FILTER SELECTED ARRAY
# ============================================================

df = df[df['array_num'] == array].copy()

if df.empty:
    raise ValueError(
        f'Array {array} was not found in the input file.'
    )

print(f'Map: {map_name}')
print(f'Array selected: {array}')
print(f'Number of indentations: {len(df)}')


# ============================================================
# 4. CALCULATE SAMPLE ELASTIC MODULUS
# ============================================================

# 1/Er = (1 - nu_s^2)/E + (1 - nu_i^2)/E_i
#
# All modulus values are expressed in MPa.

Er = pd.to_numeric(
    df['Reduced Mod. [MPa]'],
    errors='coerce'
)

denominator = (
    (1 / Er)
    - ((1 - indenter_poisson**2) / indenter_modulus)
)

df['Elastic Modulus [MPa]'] = (
    (1 - poisson**2) / denominator
)

# Remove physically invalid modulus values
df.loc[
    (Er <= 0) | (denominator <= 0),
    'Elastic Modulus [MPa]'
] = float('nan')


# ============================================================
# 5. CREATE SLICE OUTPUT
# ============================================================

# X and Y correspond to FemtoTools Y and Z positions.
#
# The original export contains "Contact Point [um]",
# which is preserved below as DEPTH.
#
# The user-defined nominal depth is used for output naming
# only; the properties are not interpolated at that depth.
#
# LOAD is omitted because it is not available in the
# input file.

out_df = pd.DataFrame({
    'TestID': df['test_num'].astype(str),
    'X': df['Pos Y [um]'],
    'Y': df['Pos Z [um]'],
    'DEPTH': df['Contact Point [um]'],
    'STIFFNESS': df['stiffness [-]'],
    'HARDNESS': df['Hardness [MPa]'],
    'MODULUS': df['Elastic Modulus [MPa]'],
})


# ============================================================
# 6. SAVE OUTPUT FILE
# ============================================================

out_df.to_csv(
    output_file,
    sep='\t',
    index=False
)


# ============================================================
# 7. DISPLAY SUMMARY
# ============================================================

print('\nExtraction completed successfully!')
print(f'Output file: {output_file}')
print(f'Map: {map_name}')
print(f'Number of exported indentations: {len(out_df)}')

print('\nFirst five measurements:')
print(out_df.head())

print('\nMissing values per column:')
print(out_df.isna().sum())