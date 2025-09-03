import igraph as ig
from itertools import combinations
import matplotlib.pyplot as plt
from tqdm import tqdm
import matplotlib.patches as patches
import numpy as np
import math
import os
import pandas as pd
from scipy.stats import fisher_exact, spearmanr, pearsonr
import argparse


#############################################
# Extraction and Preprocessing of the Raw Data
# Place the downloaded raw data into the "./GMrepo_Data" directory
def get_data():
    print("Extraction and Preprocessing of the Raw Data")
    # Create a directory for storing processed data
    os.makedirs("./data", exist_ok = True)

    #Taxon co-occurrence data and Relative abundances
    cooccurences = pd.read_csv('./GMrepo_Data/species_cooccurence.txt', sep='\t')
    cooccurences.to_csv('./data/cooccurence.csv', index=False)

    abundance = pd.read_csv('./GMrepo_Data/species_abundance.txt', sep='\t')
    abundance.to_csv('./data/abundance.csv', index=False)

    # Filter MeSH and taxonomy tables
    mesh_data = pd.read_csv('./GMrepo_Data/mesh_data.txt', sep='\t')
    diseases = cooccurences['disease'].unique()
    filtered_mesh_data = mesh_data[mesh_data['uid'].isin(diseases)]
    filtered_mesh_data.to_csv('./data/filtered_mesh_data.csv', index=False)

    taxons = pd.read_csv('./GMrepo_Data/superkingdom2descendents.txt', sep='\t')
    unique_taxons = pd.concat([cooccurences['taxon1'], cooccurences['taxon2']]).unique()
    filtered_taxons = taxons[taxons['ncbi_taxon_id'].isin(unique_taxons)]
    filtered_taxons.to_csv('./data/filtered_taxons.csv', index=False)

    # Count the frequency of each disease
    disease_counts = cooccurences['disease'].value_counts()
    disease_counts_df = pd.DataFrame(disease_counts).reset_index()
    disease_counts_df.columns = ['disease', 'count']
    disease_counts_df = pd.merge(disease_counts_df, filtered_mesh_data,
                                 how='inner', left_on='disease', right_on='uid').drop(
        columns=['uid', 'note', "mappingTo"])
    disease_counts_df.to_csv('./data/disease_counts.csv', index=False)

    samples_loaded = pd.read_csv('./GMrepo_Data/samples_loaded.txt', sep='\t')
    sample_to_disease_info = pd.read_csv('./GMrepo_Data/sample_to_disease_info.txt', sep='\t')

    # Map run_id and load_id to diseases as well as keep QC-passed samples only
    map_ids = []
    for d in diseases:
        run_ids = sample_to_disease_info.loc[sample_to_disease_info['disease'] == d, 'run_id']
        for run_id in run_ids:
            matched = samples_loaded.loc[samples_loaded['accession_id'] == run_id, 'uid']
            if not matched.empty:
                uid = matched.values[0]
                # QCStatus
                qc_row = samples_loaded.loc[samples_loaded['uid'] == uid]
                if qc_row.empty or qc_row['QCStatus'].values[0] == 0:
                    continue
                map_ids.append({'disease': d, 'run_id': run_id, 'load_id': uid})

    map_ids_df = pd.DataFrame(map_ids)
    map_ids_df.to_csv('./data/map_ids.csv', index=False)

### Data Validation
# Extract disease-associated abundances at the genus and species levels
def extract_disease_abundance(disease):
    print(f"-----Extract disease-associated abundances of disease:{disease}-----")
    # Create output directories for genus and species results
    os.makedirs(f"./output/{disease}/disease_abundance/genus", exist_ok = True)
    os.makedirs(f"./output/{disease}/disease_abundance/species", exist_ok = True)

    # Load abundance data and the mapping results of ids
    abundance = pd.read_csv('./data/abundance.csv', sep=',')
    map_ids = pd.read_csv('./data/map_ids.csv', sep=',')

    # Get load_ids associated with the given disease
    load_ids = map_ids.loc[map_ids['disease'] == disease, 'load_id']
    filtered_lids = []

    for lid in load_ids:
        # Select abundance records for the current load_id
        lid_abundance = abundance[abundance['loaded_uid'] == lid]
        if lid_abundance.empty:
            continue

        # Skip samples dominated by a single taxon (>=99.99%)
        if (lid_abundance['relative_abundance'] >= 99.99).any():
            continue

        # Record load_id that passed the filtering
        filtered_lids.append(lid)

        # Filter out low-abundance taxa (<=0.1%)
        lid_abundance_filtered = lid_abundance[lid_abundance['relative_abundance'] > 0.1]

        # Separate abundances in genus and species level
        genus_part = lid_abundance_filtered[lid_abundance_filtered['taxon_rank_level'] == 'genus']
        species_part = lid_abundance_filtered[lid_abundance_filtered['taxon_rank_level'] == 'species']

        # Save results into respective directories
        if not genus_part.empty:
            genus_part.to_csv(f"./output/{disease}/disease_abundance/genus/{lid}.txt", index=False)
        if not species_part.empty:
            species_part.to_csv(f"./output/{disease}/disease_abundance/species/{lid}.txt", index=False)

# Calculate Fisher, Pearson and Spearman
def calculate(disease):
    print(f"Calculate Fisher, Pearson and Spearman of disease:{disease}")

    os.makedirs(f'./output/{disease}/load_abundance', exist_ok= True)

    cooccurences = pd.read_csv('./data/cooccurence.csv', sep=',')
    network = cooccurences[cooccurences['disease'] == disease]

    results = []

    # Loop through species and genus levels
    for level in ["species", "genus"]:
        # Path to abundance files
        f_datapath = f'./output/{disease}/disease_abundance/{level}'
        # Keep only pairs of the current taxonomic level
        network_level  = network[network['taxon_rank_level'] == level]

        # all candidate taxon pairs
        for row in network_level .itertuples(index=False):
            taxon1 = int(row.taxon1)
            taxon2 = int(row.taxon2)

            # Initialize occurrence counters
            sample_count_co = 0
            sample_count_taxon1_only = 0
            sample_count_taxon2_only = 0
            sample_count_none = 0

            # Store abundances of taxon1, taxon2, and sample names
            abundances_taxon1 = []
            abundances_taxon2 = []
            sample_names = []

            # Scan every sample file under the current level
            for filename in os.listdir(f_datapath):
                if filename.endswith(".txt"):
                    file_path = os.path.join(f_datapath, filename)
                    df = pd.read_csv(file_path)

                    # Presence/absence of each taxon in this sample
                    taxon_list = df["ncbi_taxon_id"].astype(str).tolist()
                    has_taxon1 = str(taxon1) in taxon_list
                    has_taxon2 = str(taxon2) in taxon_list

                    # Update occurrence counters
                    if has_taxon1 and has_taxon2:
                        sample_count_co += 1
                    elif has_taxon1:
                        sample_count_taxon1_only += 1
                    elif has_taxon2:
                        sample_count_taxon2_only += 1
                    else:
                        sample_count_none += 1

                    # Collect relative abundances
                    taxon_dict = dict(zip(df['ncbi_taxon_id'], df['relative_abundance']))
                    abundance1 = taxon_dict.get(taxon1, 0.0)
                    abundance2 = taxon_dict.get(taxon2, 0.0)

                    abundances_taxon1.append(abundance1)
                    abundances_taxon2.append(abundance2)
                    sample_names.append(filename)

            # Save the abundance
            out_df = pd.DataFrame([abundances_taxon1, abundances_taxon2],
                                  columns=sample_names,
                                  index=[taxon1, taxon2])
            out_file_pair = os.path.join(f'./output/{disease}/load_abundance', f'{taxon1}_{taxon2}.csv')
            out_df.to_csv(out_file_pair)

            # Statistical tests: Fisher (with odds ratio), Pearson, Spearman
            table = [
                [sample_count_co, sample_count_taxon1_only],
                [sample_count_taxon2_only, sample_count_none]
            ]
            oddsr, fisher_p = fisher_exact(table)
            if np.isinf(oddsr):
                oddsr = 1

            if np.std(abundances_taxon1) == 0 or np.std(abundances_taxon2) == 0:
                pearson_coef, p_pearson = np.nan, np.nan
                spearman_coef, p_spearman = np.nan, np.nan
            else:
                pearson_coef, p_pearson = pearsonr(abundances_taxon1, abundances_taxon2)
                spearman_coef, p_spearman = spearmanr(abundances_taxon1, abundances_taxon2)

            # Record results when counts/p-values are available
            if (p_pearson is not None or p_spearman is not None or oddsr is not None) and \
                    ((sample_count_co > 0) or (sample_count_taxon1_only > 0) or (sample_count_taxon2_only > 0)):
                results.append({
                        'disease': disease,
                        'taxon_rank_level': level,
                        'taxon1': taxon1,
                        'taxon2': taxon2,
                        'pvalue_pearson': p_pearson,
                        'coef_pearson': pearson_coef,
                        'pvalue_spearman': p_spearman,
                        'coef_spearman': spearman_coef,
                        'sample_count_co': sample_count_co,
                        'sample_count_taxon1_only': sample_count_taxon1_only,
                        'sample_count_taxon2_only': sample_count_taxon2_only,
                        'sample_count_none': sample_count_none,
                        'odds_ratio': oddsr,
                        'fisher_pvalue': fisher_p,
                    })

    # Output the results
    df_results = pd.DataFrame(results)
    out_file = f'./output/{disease}/{disease}_cooccurence.csv'
    df_results.to_csv(out_file, index=False)

### Build Co-occurrence Network
#
def get_sig_net(network, mode, disease):
    # Define significance conditions
    conds = {
        "p":  network["pvalue_pearson"] < 0.05,
        "s":  network["pvalue_spearman"] < 0.05,
        "f":  network["fisher_pvalue"] < 0.05,
    }

    # Choose mask depending on mode
    if mode in conds:
        mask = conds[mode]
    elif mode == "p&s&f":
        mask = conds["p"] & conds["s"] & conds["f"]

    # Filter network edges
    sig_net = network[mask].copy()

    # Sort taxon IDs so (taxon1, taxon2) and (taxon2, taxon1) are the same
    taxon_sorted = sig_net.apply(lambda row: sorted([row['taxon1'], row['taxon2']]), axis=1)
    sig_net['taxon1'] = taxon_sorted.apply(lambda x: x[0])
    sig_net['taxon2'] = taxon_sorted.apply(lambda x: x[1])
    sig_net = sig_net.drop_duplicates(subset=['taxon1', 'taxon2'])

    # Save degree of significant nodes under "psf" mode
    if mode == "p&s&f":
        if sig_net.empty:
            node_df = pd.DataFrame(columns=["taxon_id", "degree"])
        else:
            both = pd.concat([sig_net['taxon1'], sig_net['taxon2']], ignore_index=True)
            degree = both.value_counts().rename("degree").reset_index().rename(columns={"index": "taxon_id"})
            node_df = degree.sort_values("degree", ascending=False).reset_index(drop=True)

        node_df.to_csv(f'./output/{disease}/{disease}_sig_degree.csv', index=False)
        sig_net.to_csv(f'./output/{disease}/{disease}_sig_cooccurence.csv', index=False)
    return sig_net

def build_network(disease):
    print(f"building the network of disease:{disease}")

    net = pd.read_csv(f'./output/{disease}/{disease}_cooccurence.csv', sep=',')
    filtered_taxons = pd.read_csv('./data/filtered_taxons.csv')

    #Load taxonomy names & ranks for node labels/colors
    id_to_name = {str(x): str(y)
                  for x, y in zip(
            filtered_taxons['ncbi_taxon_id'],
            filtered_taxons['scientific_name']
        )
                  }
    id_to_rank = {str(x): str(y).lower()
                  for x, y in zip(
            filtered_taxons['ncbi_taxon_id'],
            filtered_taxons['node_rank']
        )
                  }

    # Define analysis modes and mapping to coefficients/p-values/names
    modes = ["p", "s", "f", "p&s&f"]
    coef_map = {
        "p": "coef_pearson",
        "s": "coef_spearman",
        "f": "odds_ratio",
        "p&s&f": "coef_pearson"
    }
    pval_map = {
        "p": "pvalue_pearson",
        "s": "pvalue_spearman",
        "f": "fisher_pvalue",
        "p&s&f": "pvalue_pearson"
    }
    name_map = {
        "p": "Pearson",
        "s": "Spearman",
        "f": "Fisher",
        "p&s&f": "All"
    }

    # Node and edge size scaling
    node_min, node_max = 80, 250
    edge_min, edge_max = 0.8, 8
    degree_floor = 5
    color_map = {'genus': '#4C78A8', 'species': '#F58518', 'no rank': 'grey'}

    # Create 2x2 subplot for 4 modes and plot it
    fig, axes = plt.subplots(2, 2, figsize=(54, 42))
    for ax, mode in zip(axes.ravel(), modes):
        sig_net = get_sig_net(net, mode, disease)
        coef_name = coef_map[mode]
        pval_name = pval_map[mode]

        if sig_net.empty:
            ax.text(0.5, 0.5, f"No significant edges ({mode})",
                    ha='center', va='center', color='red', fontsize=22)
            ax.set_title(f"{disease} ({mode})", fontsize=16, fontweight="bold")
            ax.axis('off')
        else:
            nodes = pd.concat([sig_net['taxon1'], sig_net['taxon2']]).unique()
            if len(nodes) > 100:
                sig_net = sig_net.sort_values(pval_name).head(100)
                nodes = pd.concat([sig_net['taxon1'], sig_net['taxon2']]).unique()

            node2idx = {name: i for i, name in enumerate(nodes)}

            g = ig.Graph()
            g.add_vertices(len(nodes))

            edges = [(node2idx[row['taxon1']], node2idx[row['taxon2']])
                     for _, row in sig_net.iterrows()]
            g.add_edges(edges)

            degrees = g.degree()
            max_deg = max(degrees) if degrees else 1
            sizes = [node_min + (d / max_deg) * (node_max - node_min) for d in degrees]

            degree_high = max(degree_floor, int(max_deg))

            g.vs["name"] = nodes
            labels = []
            ranks = []
            for n, degree in zip(nodes, degrees):
                key = str(int(n)) if pd.notna(n) else ''
                name = id_to_name.get(key, str(n))
                ranks.append(id_to_rank.get(key, 'no rank'))
                name = name.replace(" ", "\n")
                labels.append(name)

                '''if degree >= degree_high:
                    name = name.replace(" ", "\n")
                    labels.append(name)
                else:
                    labels.append("")'''

            g.vs["label"] = labels
            g.vs["rank"] = ranks

            g.vs["shape"] = ["square" if d >= degree_high else "circle" for d in degrees]
            g.vs["color"] = [color_map[r] for r in ranks]

            coefs = sig_net[coef_name].tolist()
            max_coef = max(abs(c) for c in coefs) if coefs else 1
            weights = [edge_min + (abs(c)/max_coef)*(edge_max - edge_min) for c in coefs]
            edge_colors = ['#518463' if c > 0 else '#D15C6B' for c in coefs]

            layout = g.layout("fr")
            ig.plot(
                g,
                target=ax,
                layout=layout,
                vertex_label=g.vs["label"],
                vertex_color=g.vs["color"],
                vertex_label_size=18,
                vertex_size=sizes,
                vertex_frame_width=0.5,
                vertex_shape=g.vs["shape"],
                edge_color=edge_colors,
                edge_width=weights
            )
            ax.set_title(f"{disease} ({name_map[mode]})", fontsize=28, fontweight="bold")

        rect = patches.Rectangle(
            (0, 0), 1, 1, transform=ax.transAxes,
            linewidth=5, edgecolor='black', facecolor='none', zorder=10
        )
        ax.add_patch(rect)

    plt.tight_layout()
    path = f"./output/{disease}/{disease}.png"
    plt.savefig(path, dpi=300)
    plt.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='build network')
    parser.add_argument('--mode', '-m',
                        action='store_true',
                        help = 'Do you want to analysis all the diseases (default: False)',
                        default= False
    )
    parser.add_argument(
        '--disease', '-d',
        type=str,
        help='MeSH ID of the disease'
    )
    args = parser.parse_args()

    if not args.mode and args.disease is None:
        parser.error("argument --disease/-d is required when --mode/-m is False")

    # Run all the diseases
    if args.mode:
        print("------Running analysis for ALL diseases------")
        get_data()

        disease_counts = pd.read_csv('./data/disease_counts.csv', index_col=False)
        diseases = disease_counts['disease'].unique()
        for disease in tqdm(list(reversed(diseases)), desc="Building networks"):
            extract_disease_abundance(disease)
            calculate(disease)
            build_network(disease)

    # Only run the selected disease
    else:
        # Extraction and Preprocessing of the Raw Data
        Data_Process = True
        if Data_Process:
            get_data()

        #Data Validation
        # Extract disease-associated abundances
        Extract_Disease_Abundance = True
        if Extract_Disease_Abundance:
            extract_disease_abundance(args.disease)

        # Calculate Fisher, Pearson and Spearman
        calculate_analysis = True
        if calculate_analysis:
            calculate(args.disease)

        # Build Co-occurrence Network
        cooccurence_network = True
        if cooccurence_network:
            build_network(args.disease)