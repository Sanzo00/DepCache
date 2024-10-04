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
# nohup python extract_triplets.py --data musique --pid 1  --start 2672 --end 5344 > ./logs/build_kg_musique_1.log 2>&1 &
# nohup python extract_triplets.py --data musique --pid 2  --start 5344 --end 8016 > ./logs/build_kg_musique_2.log 2>&1 &
# nohup python extract_triplets.py --data musique --pid 3  --start 8016 --end 10690 > ./logs/build_kg_musique_3.log 2>&1 &
# nohup python extract_triplets.py --data musique --pid 0  --start 0 --end 2672 > ./logs/build_kg_musique_0.log 2>&1 &
