"""
Topic Modeling and Clustering for Genomic Texts
================================================

Groups texts into topics using TF-IDF, NMF, and k-means clustering.
"""

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


class TopicModeler:
    """Topic modeling and clustering for genomic texts."""
    
    def __init__(self, n_topics=5, n_top_words=10):
        self.n_topics = n_topics
        self.n_top_words = n_top_words
        self.vectorizer = None
        self.nmf_model = None
        self.lda_model = None
        self.kmeans_model = None
        self.feature_names = None
        
    def preprocess_text(self, text):
        """Basic text preprocessing."""
        # Convert to lowercase and remove extra spaces
        text = text.lower().strip()
        return text
    
    def fit_tfidf_kmeans(self, texts):
        """Fit TF-IDF + K-means clustering."""
        print("Fitting TF-IDF + K-means...")
        
        # TF-IDF vectorization
        self.vectorizer = TfidfVectorizer(
            max_features=500,
            min_df=2,
            max_df=0.8,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        self.feature_names = self.vectorizer.get_feature_names_out()
        
        # K-means clustering
        self.kmeans_model = KMeans(
            n_clusters=self.n_topics,
            random_state=42,
            n_init=10
        )
        
        cluster_labels = self.kmeans_model.fit_predict(tfidf_matrix)
        
        # Calculate silhouette score
        silhouette = silhouette_score(tfidf_matrix, cluster_labels)
        print(f"Silhouette score: {silhouette:.3f}")
        
        return cluster_labels, tfidf_matrix
    
    def fit_nmf(self, texts):
        """Fit Non-negative Matrix Factorization for topic modeling."""
        print("Fitting NMF topic model...")
        
        # Use TF-IDF for NMF
        vectorizer = TfidfVectorizer(
            max_features=500,
            min_df=2,
            max_df=0.8,
            stop_words='english'
        )
        
        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
        
        # NMF model
        self.nmf_model = NMF(
            n_components=self.n_topics,
            random_state=42,
            max_iter=200
        )
        
        W = self.nmf_model.fit_transform(tfidf_matrix)
        H = self.nmf_model.components_
        
        # Get dominant topic for each document
        topic_labels = np.argmax(W, axis=1)
        
        return topic_labels, H, feature_names
    
    def fit_lda(self, texts):
        """Fit Latent Dirichlet Allocation for topic modeling."""
        print("Fitting LDA topic model...")
        
        # Use count vectorizer for LDA
        vectorizer = CountVectorizer(
            max_features=500,
            min_df=2,
            max_df=0.8,
            stop_words='english'
        )
        
        count_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()
        
        # LDA model
        self.lda_model = LatentDirichletAllocation(
            n_components=self.n_topics,
            random_state=42,
            max_iter=50
        )
        
        W = self.lda_model.fit_transform(count_matrix)
        H = self.lda_model.components_
        
        # Get dominant topic for each document
        topic_labels = np.argmax(W, axis=1)
        
        return topic_labels, H, feature_names
    
    def get_top_words(self, H, feature_names, n_words=10):
        """Extract top words for each topic."""
        topics = []
        for topic_idx, topic in enumerate(H):
            top_indices = topic.argsort()[-n_words:][::-1]
            top_words = [feature_names[i] for i in top_indices]
            topics.append({
                'topic_id': topic_idx,
                'top_words': top_words,
                'weights': [float(topic[i]) for i in top_indices]
            })
        return topics
    
    def get_cluster_keywords(self, cluster_labels, tfidf_matrix, n_words=10):
        """Extract keywords for each cluster using TF-IDF."""
        cluster_keywords = []
        
        for cluster_id in range(self.n_topics):
            # Get documents in this cluster
            cluster_docs = np.where(cluster_labels == cluster_id)[0]
            
            if len(cluster_docs) == 0:
                cluster_keywords.append({
                    'cluster_id': cluster_id,
                    'keywords': [],
                    'size': 0
                })
                continue
            
            # Sum TF-IDF scores for documents in cluster
            cluster_tfidf = tfidf_matrix[cluster_docs].sum(axis=0).A1
            
            # Get top words
            top_indices = cluster_tfidf.argsort()[-n_words:][::-1]
            top_words = [self.feature_names[i] for i in top_indices]
            
            cluster_keywords.append({
                'cluster_id': cluster_id,
                'keywords': top_words,
                'size': len(cluster_docs),
                'scores': [float(cluster_tfidf[i]) for i in top_indices]
            })
        
        return cluster_keywords
    
    def assign_topic_names(self, topics_info):
        """Assign interpretable names to topics based on top words."""
        topic_names = []
        
        for topic in topics_info:
            top_words = topic.get('keywords', topic.get('top_words', []))
            
            # Heuristic naming based on keywords
            if any(word in ['gwas', 'association', 'snp', 'variant'] for word in top_words):
                name = "GWAS & Association Studies"
            elif any(word in ['expression', 'gene', 'rna', 'transcriptomic'] for word in top_words):
                name = "Gene Expression & Regulation"
            elif any(word in ['risk', 'disease', 'alzheimer', 'dementia'] for word in top_words):
                name = "Disease Risk & Pathology"
            elif any(word in ['function', 'functional', 'protein', 'pathway'] for word in top_words):
                name = "Functional Studies"
            elif any(word in ['analysis', 'study', 'cohort', 'meta'] for word in top_words):
                name = "Analytical Methods"
            else:
                name = f"Topic {topic['cluster_id'] if 'cluster_id' in topic else topic['topic_id']}"
            
            topic_names.append(name)
        
        return topic_names


def analyze_topics(input_file: str, n_topics=5, output_dir='.'):
    """Perform topic modeling analysis on corpus."""
    print(f"\n{'='*60}")
    print(f"Topic Modeling Analysis (k={n_topics} topics)")
    print(f"{'='*60}\n")
    
    # Load data
    df = pd.read_csv(input_file)
    texts = df['text'].tolist()
    text_ids = df['text_id'].tolist()
    
    modeler = TopicModeler(n_topics=n_topics, n_top_words=10)
    
    # Method 1: TF-IDF + K-means
    print("\n--- Method 1: TF-IDF + K-means Clustering ---")
    kmeans_labels, tfidf_matrix = modeler.fit_tfidf_kmeans(texts)
    cluster_keywords = modeler.get_cluster_keywords(kmeans_labels, tfidf_matrix)
    kmeans_topic_names = modeler.assign_topic_names(cluster_keywords)
    
    # Method 2: NMF
    print("\n--- Method 2: Non-negative Matrix Factorization (NMF) ---")
    nmf_labels, nmf_H, nmf_features = modeler.fit_nmf(texts)
    nmf_topics = modeler.get_top_words(nmf_H, nmf_features)
    nmf_topic_names = modeler.assign_topic_names(nmf_topics)
    
    # Method 3: LDA
    print("\n--- Method 3: Latent Dirichlet Allocation (LDA) ---")
    lda_labels, lda_H, lda_features = modeler.fit_lda(texts)
    lda_topics = modeler.get_top_words(lda_H, lda_features)
    lda_topic_names = modeler.assign_topic_names(lda_topics)
    
    # Create results dataframe
    results_df = df.copy()
    results_df['kmeans_topic'] = kmeans_labels
    results_df['kmeans_topic_name'] = [kmeans_topic_names[i] for i in kmeans_labels]
    results_df['nmf_topic'] = nmf_labels
    results_df['nmf_topic_name'] = [nmf_topic_names[i] for i in nmf_labels]
    results_df['lda_topic'] = lda_labels
    results_df['lda_topic_name'] = [lda_topic_names[i] for i in lda_labels]
    
    # Save results
    results_df.to_csv(f'{output_dir}/topic_assignments.csv', index=False)
    
    # Save topic information
    topic_info = {
        'n_topics': n_topics,
        'kmeans_clusters': [
            {
                **cluster_keywords[i],
                'topic_name': kmeans_topic_names[i]
            }
            for i in range(n_topics)
        ],
        'nmf_topics': [
            {
                **nmf_topics[i],
                'topic_name': nmf_topic_names[i]
            }
            for i in range(n_topics)
        ],
        'lda_topics': [
            {
                **lda_topics[i],
                'topic_name': lda_topic_names[i]
            }
            for i in range(n_topics)
        ]
    }
    
    with open(f'{output_dir}/topic_info.json', 'w') as f:
        json.dump(topic_info, f, indent=2)
    
    # Print topic summaries
    print("\n" + "="*60)
    print("TOPIC SUMMARIES")
    print("="*60)
    
    print("\n### K-Means Clusters ###")
    for i, cluster in enumerate(cluster_keywords):
        print(f"\nCluster {i}: {kmeans_topic_names[i]} (n={cluster['size']})")
        print(f"Keywords: {', '.join(cluster['keywords'][:8])}")
    
    print("\n### NMF Topics ###")
    for i, topic in enumerate(nmf_topics):
        print(f"\nTopic {i}: {nmf_topic_names[i]}")
        print(f"Top words: {', '.join(topic['top_words'][:8])}")
    
    print("\n### LDA Topics ###")
    for i, topic in enumerate(lda_topics):
        print(f"\nTopic {i}: {lda_topic_names[i]}")
        print(f"Top words: {', '.join(topic['top_words'][:8])}")
    
    # Show example texts for each cluster
    print("\n" + "="*60)
    print("EXAMPLE TEXTS PER TOPIC (K-Means)")
    print("="*60)
    
    for cluster_id in range(n_topics):
        cluster_texts = results_df[results_df['kmeans_topic'] == cluster_id]
        print(f"\n### {kmeans_topic_names[cluster_id]} (n={len(cluster_texts)}) ###")
        
        for idx, row in cluster_texts.head(2).iterrows():
            print(f"\n[{row['text_id']}] {row['text'][:150]}...")
    
    return results_df, topic_info, modeler


def create_visualizations(results_df, topic_info, output_dir='.'):
    """Create visualizations for topic analysis."""
    print("\n" + "="*60)
    print("Generating Visualizations")
    print("="*60)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Topic Modeling Results', fontsize=16, fontweight='bold')
    
    # 1. K-means cluster distribution
    ax1 = axes[0, 0]
    cluster_counts = results_df['kmeans_topic_name'].value_counts()
    cluster_counts.plot(kind='barh', ax=ax1, color='steelblue')
    ax1.set_title('K-Means Cluster Distribution')
    ax1.set_xlabel('Number of Documents')
    ax1.set_ylabel('Cluster')
    
    # 2. NMF topic distribution
    ax2 = axes[0, 1]
    nmf_counts = results_df['nmf_topic_name'].value_counts()
    nmf_counts.plot(kind='barh', ax=ax2, color='coral')
    ax2.set_title('NMF Topic Distribution')
    ax2.set_xlabel('Number of Documents')
    ax2.set_ylabel('Topic')
    
    # 3. LDA topic distribution
    ax3 = axes[1, 0]
    lda_counts = results_df['lda_topic_name'].value_counts()
    lda_counts.plot(kind='barh', ax=ax3, color='mediumseagreen')
    ax3.set_title('LDA Topic Distribution')
    ax3.set_xlabel('Number of Documents')
    ax3.set_ylabel('Topic')
    
    # 4. Top keywords word cloud style bar chart
    ax4 = axes[1, 1]
    all_keywords = []
    for cluster in topic_info['kmeans_clusters']:
        all_keywords.extend(cluster['keywords'][:5])
    
    keyword_counts = Counter(all_keywords)
    top_keywords = dict(keyword_counts.most_common(15))
    
    ax4.barh(list(top_keywords.keys()), list(top_keywords.values()), color='mediumpurple')
    ax4.set_title('Most Frequent Keywords Across Topics')
    ax4.set_xlabel('Frequency')
    ax4.set_ylabel('Keyword')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/topic_analysis.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved topic_analysis.png")
    
    # Create detailed topic keywords visualization
    fig2, ax = plt.subplots(figsize=(12, 8))
    
    n_topics = len(topic_info['kmeans_clusters'])
    y_positions = []
    labels = []
    
    for i, cluster in enumerate(topic_info['kmeans_clusters']):
        keywords = cluster['keywords'][:8]
        topic_name = cluster['topic_name']
        
        y_pos = i * 10
        y_positions.append(y_pos)
        labels.append(f"{topic_name}\n(n={cluster['size']})")
        
        # Plot keywords for this topic
        for j, keyword in enumerate(keywords):
            ax.text(j, y_pos, keyword, ha='center', va='center',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.7),
                   fontsize=9)
    
    ax.set_ylim(-5, n_topics * 10)
    ax.set_xlim(-1, 8)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xticks([])
    ax.set_title('Top Keywords per Topic Cluster', fontsize=14, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/topic_keywords.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved topic_keywords.png")
    
    print("\n✓ All visualizations saved!")


if __name__ == '__main__':
    # Run topic modeling
    results_df, topic_info, modeler = analyze_topics('texts.csv', n_topics=5)
    
    # Create visualizations
    create_visualizations(results_df, topic_info)
    
    print("\n✓ Topic modeling complete!")

