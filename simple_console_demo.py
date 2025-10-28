#!/usr/bin/env python3
"""
Simple Console Music Recommendation System
Back to basics - console only version
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class SimpleConsoleRecommender:
    def __init__(self):
        print("🎵 Simple Console Music Recommendation System")
        print("=" * 50)
        self.df = None
        self.audio_features = None
        self.feature_names = [
            'danceability', 'energy', 'loudness', 'speechiness',
            'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
        ]
        
    def load_data(self):
        """Load the 20% dataset"""
        print("📊 Loading data...")
        try:
            self.df = pd.read_csv('data_20percent.csv')
            print(f"✅ Loaded {len(self.df):,} songs successfully!")
            
            # Clean data
            self.df = self.df.dropna(subset=['name', 'artists'] + self.feature_names)
            print(f"✅ After cleaning: {len(self.df):,} songs available")
            
            # Normalize audio features
            scaler = StandardScaler()
            self.audio_features = scaler.fit_transform(self.df[self.feature_names])
            
            return True
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def search_songs(self, query, limit=10):
        """Search for songs by name or artist"""
        print(f"\n🔍 Searching for: '{query}'")
        
        # Search in name and artists
        name_matches = self.df[self.df['name'].str.contains(query, case=False, na=False)]
        artist_matches = self.df[self.df['artists'].str.contains(query, case=False, na=False)]
        
        # Combine and remove duplicates
        results = pd.concat([name_matches, artist_matches]).drop_duplicates()
        
        if results.empty:
            print("❌ No songs found!")
            return pd.DataFrame()
        
        # Sort by popularity
        results = results.nlargest(limit, 'popularity')
        
        print(f"✅ Found {len(results)} songs:")
        for i, (_, song) in enumerate(results.iterrows(), 1):
            print(f"{i:2d}. {song['name'][:40]:<40} | Artist: {song['artists'][:25]:<25} | Pop: {song['popularity']:2d}")
        
        return results
    
    def recommend_by_audio_features(self, song_name, n_recommendations=5):
        """Get recommendations based on audio similarity"""
        print(f"\n🎯 Getting recommendations for: '{song_name}'")
        
        # Find the song
        song_matches = self.df[self.df['name'].str.contains(song_name, case=False, na=False)]
        
        if song_matches.empty:
            print("❌ Song not found!")
            return pd.DataFrame()
        
        # Use first match
        target_song = song_matches.iloc[0]
        target_idx = song_matches.index[0]
        
        print(f"🎵 Target: {target_song['name']} by {target_song['artists']}")
        
        # Calculate similarity with all songs
        target_features = self.audio_features[target_idx].reshape(1, -1)
        similarities = cosine_similarity(target_features, self.audio_features).flatten()
        
        # Get most similar songs (excluding the target song)
        similar_indices = similarities.argsort()[::-1][1:n_recommendations+1]
        recommendations = self.df.iloc[similar_indices].copy()
        recommendations['similarity'] = similarities[similar_indices]
        
        print(f"\n🎤 Top {n_recommendations} recommendations:")
        for i, (_, rec) in enumerate(recommendations.iterrows(), 1):
            print(f"{i}. {rec['name'][:35]:<35} | Artist: {rec['artists'][:20]:<20} | Similarity: {rec['similarity']:.3f}")
        
        return recommendations
    
    def show_song_details(self, song_name):
        """Show detailed information about a song"""
        song_matches = self.df[self.df['name'].str.contains(song_name, case=False, na=False)]
        
        if song_matches.empty:
            print("❌ Song not found!")
            return
        
        song = song_matches.iloc[0]
        print(f"\n🎵 Song Details:")
        print(f"Name: {song['name']}")
        print(f"Artist: {song['artists']}")
        print(f"Popularity: {song['popularity']}")
        print(f"Year: {song.get('year', 'N/A')}")
        
        print(f"\n🎼 Audio Features:")
        for feature in self.feature_names:
            value = song[feature]
            print(f"  {feature:<15}: {value:.3f}")
    
    def interactive_menu(self):
        """Interactive console menu"""
        if not self.load_data():
            print("❌ Failed to load data. Exiting...")
            return
        
        print(f"\n🎮 Interactive Menu")
        print("=" * 30)
        
        while True:
            print(f"\nChoose an option:")
            print("1. Search songs")
            print("2. Get recommendations")
            print("3. Show song details")
            print("4. Show dataset stats")
            print("5. Exit")
            
            choice = input("\nEnter your choice (1-5): ").strip()
            
            if choice == '1':
                query = input("Enter song name or artist: ").strip()
                if query:
                    self.search_songs(query)
            
            elif choice == '2':
                song_name = input("Enter song name for recommendations: ").strip()
                if song_name:
                    n = input("Number of recommendations (default 5): ").strip()
                    n = int(n) if n.isdigit() else 5
                    self.recommend_by_audio_features(song_name, n)
            
            elif choice == '3':
                song_name = input("Enter song name for details: ").strip()
                if song_name:
                    self.show_song_details(song_name)
            
            elif choice == '4':
                print(f"\n📊 Dataset Statistics:")
                print(f"Total songs: {len(self.df):,}")
                print(f"Unique artists: {self.df['artists'].nunique():,}")
                print(f"Year range: {self.df['year'].min():.0f} - {self.df['year'].max():.0f}")
                print(f"Popularity range: {self.df['popularity'].min()} - {self.df['popularity'].max()}")
                print(f"Average liveness: {self.df['liveness'].mean():.3f}")
            
            elif choice == '5':
                print("👋 Thanks for using the music recommender!")
                break
            
            else:
                print("❌ Invalid choice. Please try again.")

def main():
    """Main function"""
    recommender = SimpleConsoleRecommender()
    recommender.interactive_menu()

if __name__ == "__main__":
    main()