####### processing rgb dataset
# nohup python extract_triplets.py --data rgb --pid 0  --start 0 --end 2910 > ./logs/build_kg_rgb_0.log 2>&1 &
# nohup python extract_triplets.py --data rgb --pid 1  --start 2930 --end 5820 > ./logs/build_kg_rgb_1.log 2>&1 &
# nohup python extract_triplets.py --data rgb --pid 2  --start 5820 --end 8730 > ./logs/build_kg_rgb_2.log 2>&1 &
# nohup python extract_triplets.py --data rgb --pid 3  --start 8730 --end 11641 > ./logs/build_kg_rgb_3.log 2>&1 &

####### processing squad dataset
# nohup python extract_triplets.py --data squad --pid 1  --start 4724 --end 9448 > ./logs/build_kg_squad_1.log 2>&1 &
# nohup python extract_triplets.py --data squad --pid 2  --start 9448 --end 14172 > ./logs/build_kg_squad_2.log 2>&1 &
# nohup python extract_triplets.py --data squad --pid 3  --start 14172 --end 18896 > ./logs/build_kg_squad_3.log 2>&1 &
# nohup python extract_triplets.py --data squad --pid 0  --start 0 --end 4724 > ./logs/build_kg_squad_0.log 2>&1 &

####### processing musique dataset
# nohup python extract_triplets.py --data musique --pid 1  --start 8107 --end 16214 > ./logs/musique/build_kg_musique_1.log 2>&1 &
# nohup python extract_triplets.py --data musique --pid 2  --start 16214 --end 24321 > ./logs/musique/build_kg_musique_2.log 2>&1 &
# nohup python extract_triplets.py --data musique --pid 3  --start 24321 --end 32427 > ./logs/musique/build_kg_musique_3.log 2>&1 &
# nohup python extract_triplets.py --data musique --pid 0  --start 0 --end 8107 > ./logs/musique/build_kg_musique_0.log 2>&1 &


# nohup python extract_triplets.py --data musique --pid 1  --start 14542 --end 16214 > ./logs/musique/build_kg_musique_1_2.log 2>&1 &
# nohup python extract_triplets.py --data musique --pid 2  --start 23288 --end 24321 > ./logs/musique/build_kg_musique_2_2.log 2>&1 &
# nohup python extract_triplets.py --data musique --pid 3  --start 30780 --end 32427 > ./logs/musique/build_kg_musique_3_2.log 2>&1 &
# nohup python extract_triplets.py --data musique --pid 0  --start 6205 --end 8107 > ./logs/musique/build_kg_musique_0_2.log 2>&1 &

# nohup python extract_triplets.py --data musique --pid 0  --start 7896 --end 7948 > ./logs/musique/build_kg_musique_0_3.log 2>&1 &
# nohup python extract_triplets.py --data musique --pid 1  --start 7948 --end 8000 > ./logs/musique/build_kg_musique_0_4.log 2>&1 &
# nohup python extract_triplets.py --data musique --pid 2  --start 8000 --end 8052 > ./logs/musique/build_kg_musique_0_5.log 2>&1 &
# nohup python extract_triplets.py --data musique --pid 3  --start 8052 --end 8107 > ./logs/musique/build_kg_musique_0_6.log 2>&1 &
