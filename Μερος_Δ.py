import numpy as np
from scipy.ndimage import zoom
import math
import matplotlib.pyplot as plt
import DCT
import Run_Level_Last
import Flatten_tuples
import Huffman
import Ex_Golomp
from collections import Counter


Qstep = [ 4, 8, 16, 32]
# λιστα με ολα τα run level last ολων των frames για καθε Qstep ωστε να υπολογισω την entropy 
run_level_last_all_Frames_Qstep = [[] for _ in Qstep]
W, H = 352, 288  # Βασικές παραμέτροι της εικόνας (CIF)
frame_size_4_2_0 = int(1.5 * W * H)# 152.064 bytes για YUV 4:2:0
frame_size_4_2_2 = int(2 * W * H)  # 202.752  bytes για YUV 4:2:2
frame_size_4_4_4 = int(3 * W * H)  # 304.128  bytes για YUV 4:4:4
raw_data = np.fromfile("mobile_cif.yuv", dtype=np.uint8)
bit_rate = (frame_size_4_2_0 * 30 * 8 )*(1/1000000) # 36.495.360 bits/sec frame x number_of_frames x numbers_of_bits_to_equal_byte/10^-6 ,bit rate για 4:2:0 για 30 fps


f0 = raw_data[0:frame_size_4_2_0] # Φτιάχνω εναν μονοδιαστατο πινακα που περιεχει τα bytes του πρωτου frame

y_size = W * H  # το μεγεθως των bytes που ανιστοιχουν στο κανάλι φωτεινότητας Y
uv_size = (W // 2) * (H // 2) # το μεγεθως των bytes που ανιστοιχουν σε κάθε επίπεδο χρώματος U = V


# ΜΕΡΟΣ Β




num_frames = len(raw_data) // frame_size_4_2_0 # Βρίσκω τον αριθμό των frames
raw_frames = raw_data.reshape(num_frames, frame_size_4_2_0) # Φτιάχνω έναν δισδιάστατο πίνακα με γραμμές τον αριθμό των frames και στείλες τα bytes τους
frames = raw_frames[:, :y_size].reshape(num_frames, H, W) # Φτιάχνω έναν τρισδιάστατο πινακα ο οποιος περιεχει μονο το Υ στοιχειο απο καθε frame
number_of_blocks = (W * H) // 16

B = 4 # Block size
DCT_BLOCK_SIZE = 4

# Frames και blocks της original εικονας τα οποια χρησιμοποιουμαι για να υπολογησουμε το SAD
original_current_frame = frames[0]
original_block = np.zeros((4, 4), dtype=np.uint8)

# Ειναι Frames και blocks τα οποια περιεχουν τα ανακατασκευασμενα bytes της εικονας απο πρωιγουμενα frames και blocks και Qsteps ωστε να γινει η προβλεψη οπως θα την κανει ο decoder
reconstructed_frames_array = np.zeros((len(Qstep), num_frames,  H, W), dtype=np.uint8)
reconstructed_frame_all_Qstep = np.zeros((len(Qstep), H, W), dtype=np.uint8)
reconstructed_block = np.zeros((4, 4), dtype=np.uint8)

# Εδω ειναι οι block τα οποια προβλεψαν οι διαφορες μεθοδοι για intra προβλεψη 
Vertical_predicted_block = np.zeros((4, 4), dtype=np.uint8)
Horizontal_predicted_block = np.zeros((4, 4), dtype=np.uint8)
DC_predicted_block = np.zeros((4, 4), dtype=np.uint8)
predicted_frame = np.zeros((H, W), dtype=np.uint8)

# Σε περιπτωση που ειμαστε εκτος οριων 
out_of_bounds = np.zeros((4), dtype=np.uint8)
out_of_bounds[:] = 128

# Tα γειτονικα pixels που χρησιμοποιουμαι για την προβλεψη 
top = np.zeros((4), dtype=np.uint8)
left = np.zeros((4), dtype=np.uint8)


# χαρτης ο οποιος περιεχει μεσα μια τιμη για καθε block του τρεχον frame η οποια δηλωνει ποιο prediction χρησιμοποιηθηκε
prediction_map = np.zeros((H//4, W//4), dtype='<U10')


# Αρχηκοποιηση ενεργειας
residuals_energy = 0
original_block_energy = 0
centered_frame_energy = 0
centered_block = np.zeros((4,4), dtype=np.int32)

# Αρχηκοποιηση τιμων για worst prediction
Worst_original_block = np.zeros((4,4), dtype=np.uint8)
Worst_original_block_position = np.zeros((2), dtype=np.int32)
Worst_original_block_predictions = {"Vertical": np.zeros((4, 4), dtype=np.uint8),"Horizontal": np.zeros((4, 4), dtype=np.uint8),"DC": np.zeros((4, 4), dtype=np.uint8)}
worst_sad_frame = 0
triples_intra = [[] for _ in Qstep]
triples = []


zigzag_energy = np.zeros((4,4), dtype=np.int32)

zigzag_positions = [
    (0,0),
    (0,1), (1,0),
    (2,0), (1,1), (0,2),
    (0,3), (1,2), (2,1), (3,0),
    (3,1), (2,2), (1,3),
    (2,3), (3,2),
    (3,3)
]

# αρχικοποιησεις για τα bits που θα χριαστουν να σταλουν
num_encoded_frames = 11  # Frame 0 έως Frame 10

bits_triple = np.zeros((len(Qstep), num_encoded_frames), dtype=np.int64)
bits_cbf   = np.zeros((len(Qstep), num_encoded_frames), dtype=np.int64)
bits_intra  = np.zeros((len(Qstep), num_encoded_frames), dtype=np.int64)
bits_intre_mvd   = np.zeros((len(Qstep), num_encoded_frames), dtype=np.int64)

frame_pointer = 0
print_counter = 0
print_counter_2 = 0
# Frame 0
# Intra 4X4 
print("\n\n Intra prediction of the first frame\n\n")
# λουπα για καθε Qstep
for q in range(len(Qstep)):
    # λουπα για την προβλεψη καθε block ενως frame 
    for y in range(0, H, B):
        for x in range(0, W, B):
            
            # mode : vertical
            original_block = original_current_frame[y:y+4, x:x+4]
            if y == 0:
                Vertical_predicted_block[:B, :B] = 128
            else:
                Vertical_predicted_block[:B, :B] = reconstructed_frame_all_Qstep[q, y-1, x:x+B]

            # mode : Horizontal
            if x == 0:
                Horizontal_predicted_block[:B, :B] = 128
            else:
                Horizontal_predicted_block[:B, :B] = reconstructed_frame_all_Qstep[q, y:y+B, x-1].reshape(B, 1)

            # mode : DC
            if y == 0:
                top = out_of_bounds.astype(np.int32)
            else: 
                top = reconstructed_frame_all_Qstep[q, y-1, x:x+B].astype(np.int32)
            if x == 0:
                left = out_of_bounds.astype(np.int32) 
            else:
                left = reconstructed_frame_all_Qstep[q, y:y+B, x-1].astype(np.int32)

            # Ενώνουμε τους 4 πάνω και τους 4 αριστερούς γείτονες
            DC = np.mean(np.concatenate((top, left)))
            DC_predicted_block[:B, :B] = DC.astype(np.uint8)
            
            
            
            # SAD
            sad_vertical = np.sum(np.abs(original_block.astype(np.int32) - Vertical_predicted_block.astype(np.int32)))
            sad_horizontal = np.sum(np.abs(original_block.astype(np.int32) - Horizontal_predicted_block.astype(np.int32)))
            sad_DC = np.sum(np.abs(original_block.astype(np.int32) - DC_predicted_block.astype(np.int32)))
            sads = {"Vertical": sad_vertical,"Horizontal": sad_horizontal,"DC": sad_DC}

            best_mode = min(sads, key=sads.get)
            prediction_map[y // 4, x // 4] = best_mode
            

            # Predicted_frame
            if best_mode == "Vertical":
                predicted_frame[y:y+B, x:x+B] = Vertical_predicted_block
            elif best_mode == "Horizontal":
                predicted_frame[y:y+B, x:x+B] = Horizontal_predicted_block
            else :
                predicted_frame[y:y+B, x:x+B] = DC_predicted_block
            
            



            # Μερος Δ DCT, κβαντοποιηση, run level

            residual = original_block.astype(np.int32) - predicted_frame[y:y+B, x:x+B].astype(np.int32)

            A = DCT.create_DCT_matrix()
            dct = A @ residual @ A.T
            
            

            
            
            
            # Reconstructed_frame, ΚΒΑΝΤΟΠΟΙΗΣΗ, υπολογισμος run level last για καθε block
           
            triples = []
            # κβαντοποιηση
            K_residual = np.sign(dct/Qstep[q]) * np.floor(np.abs(dct/Qstep[q]) + 0.5)
            # αποκωδικοποιηση 
            dequantized_dct = K_residual * Qstep[q]
            reconstructed_residual = np.rint(A.T @ dequantized_dct @ A).astype(np.int32)
            reconstructed_block = np.clip(predicted_frame[y:y+B, x:x+B].astype(np.int32) + reconstructed_residual,0,255).astype(np.uint8)
            reconstructed_frame_all_Qstep[q, y:y+4, x:x+4] = reconstructed_block
            
            # run level last
            zigzag_ = np.array([
                K_residual[i, j] 
                for i, j in zigzag_positions
            ])
            triples.append(Run_Level_Last.run_level_last(zigzag_))
            rll_symbols = Run_Level_Last.run_level_last(zigzag_)
            triples_intra[q].append(triples)
            
            # Bits των συντελεστών
            bits_triple[q, 0] += sum(
                Ex_Golomp.exp_golomb_triple_length(symbol)
                for symbol in rll_symbols
            )

            # Coded block flag: 1 bit για το συγκεκριμένο 4x4
            bits_cbf[q, 0] += 1

            # Intra mode: 2 bits για το συγκεκριμένο 4x4
            bits_intra[q, 0] += 2
        
        
        

            if print_counter < 5:
                print_counter += 1
                # Μετρήσεις ενέργειας
                original_block_energy = np.sum(original_block.astype(np.int32) ** 2)
                residuals_energy = np.sum(residual ** 2)
                dct_energy = np.sum(dct ** 2)
                
                
                # Υπολογισμος ενέργεια των συντελεστων DCT
                zigzag_energy = np.array([dct[i, j] ** 2 for i, j in zigzag_positions])
                
                dct_original = A @ original_block[0:4] @ A.T
                zigzag_energy_original = np.array([dct_original[i, j] ** 2 for i, j in zigzag_positions])
                dct_energy_original = np.sum(dct_original ** 2)
                print("The percentage of the energy of the first 4 coefficients for Qstep =", Qstep[q]," in zig-zag order for the block", print_counter - 1, "on frame 0 with dct of the original frame is :", (np.sum(zigzag_energy_original[:4]) / dct_energy_original) * 100, "\n\n")
                
                print("The percentage of the energy of the first 4 coefficients for Qstep =", Qstep[q]," in zig-zag order for the block", print_counter - 1, "on frame 0 with dct of the residual is :", (np.sum(zigzag_energy[:4]) / dct_energy) * 100, "\n\n")
                
                print("Residual energy :", residuals_energy,"DCT energy :", dct_energy ,"\n\n")

for q in range(len(Qstep)):
    # Entropy
    run_level_last_all_Frames_Qstep[q].append(triples_intra[q])
    reconstructed_frames_array[q, frame_pointer] = reconstructed_frame_all_Qstep[q]

    


   










  


 

triples = []
lam = 12

# λουπα για την κωδικοποιηση των 10 πρωτον frames για καθε Qstep
for q in range(len(Qstep)):
    frame_pointer = 0
    # Μαζευει τις τριαδες καθε frame για ενα Qstep
    run_level_last_all = []
   
    
    print_counter = 0
    print("Inter prediction\n\n")
    # λουπα για καθε frame
    for i_1 in range(10) :
        print("Loop counter", i_1, "\n\n")
        
        zigzag_ALL = np.zeros((4), dtype=np.int32)
        frame_pointer += 1
        predicted_frame_RDO = np.zeros((H, W), dtype=np.uint8)
        reconstructed_frame = np.zeros((H, W), dtype=np.uint8)
        B = 16


        # RDO αρχικοποιησεις
        MVp = np.zeros((2), dtype=np.int32)
        L_y = 0
        L_x = 0
        search_range = 16

        previous_frame = reconstructed_frames_array[q, frame_pointer - 1]
        original_current_frame = frames[frame_pointer]

        # Numer of blocks ανα αξονα
        num_blocks_y = H // B
        num_blocks_x = W // B

        # Σε αυτους τους πινακες θα αποθηκευουμε MV για καθε block για καθε αξονα 
        MV_x_FS_SAD = np.zeros((num_blocks_y, num_blocks_x), dtype=np.int32)
        MV_y_FS_SAD = np.zeros((num_blocks_y, num_blocks_x), dtype=np.int32)


        # Σε αυτων τον πινακα θα αποθηκευουμε MV για καθε block για καθε αξονα για καθε λ


        MV_x_FS_RDO = np.zeros((num_blocks_y, num_blocks_x), dtype=np.int32)
        MV_y_FS_RDO = np.zeros((num_blocks_y, num_blocks_x), dtype=np.int32)


        # Blocks για υπολογισμο του RDO
        upper_block_MV = np.zeros((2), dtype=np.int32)
        left_block_MV = np.zeros((2), dtype=np.int32)
        upper_right_block_MV = np.zeros((2), dtype=np.int32)
        MVD = np.zeros((2), dtype=np.int32)

        # Πινακας για να μετραμε τα sads
        sad_count = 0 




        #
        previous_frame_block_coordinates_x = 0
        previous_frame_block_coordinates_y = 0

        

        


                    

        # Three Step Search

    
        # Blocks για υπολογισμο του RDO
        upper_block_MV = np.zeros((2), dtype=np.int32)
        left_block_MV = np.zeros((2), dtype=np.int32)
        upper_right_block_MV = np.zeros((2), dtype=np.int32)
        MVD = np.zeros((2), dtype=np.int32)

        dct_TSS = np.zeros((16, 16), dtype=np.float128)

        
        best_j = np.inf
        center_dx = 0
        center_dy = 0
        #  κεντρο 
        center_dx_RDO = 0
        center_dy_RDO = 0


        # Σε αυτων τον πινακα θα αποθηκευουμε MV για καθε block 
        MV_x_TSS_RDO = np.zeros((num_blocks_y, num_blocks_x), dtype=np.int32)
        MV_y_TSS_RDO = np.zeros((num_blocks_y, num_blocks_x), dtype=np.int32)


        sad_count = 0
        predicted_frame_SAD = np.zeros((H, W), dtype=np.uint8)


        residuals_energy = 0
        original_frame_energy = 0
        dct_energy = 0
        # Επανάληψη σε όλα τα blocks του current frame
        for y in range(num_blocks_y):
            for x in range(num_blocks_x):
                run_level_last = []
                reconstructed_block = np.zeros((B, B), dtype=np.int32)
                original_block = original_current_frame[y * B : y * B + B, x * B : x * B + B]
                center_dx = 0
                center_dy = 0


                # Αρχικοποιω μια μεταβλητη που περιεχει το καλυτερο SAD και μια αλλη για την θεση του block
                best_sad = np.inf
                best_sad_position = np.zeros((2), dtype=np.int32)

                best_j = np.inf

                best_j_position = np.zeros((1, 2), dtype=np.int32)
                
                # Υπολογιζω το MVp
                if y > 0:
                    upper_block_MV = np.array([MV_y_TSS_RDO[y - 1, x], MV_x_TSS_RDO[y - 1, x]])
                else:
                    upper_block_MV = np.array([0, 0])
                
                if x > 0:
                    left_block_MV = np.array([MV_y_TSS_RDO[y, x - 1], MV_x_TSS_RDO[y, x - 1]])
                else:
                    left_block_MV = np.array([0, 0])
                
                if y > 0 and x < num_blocks_x - 1 :
                    upper_right_block_MV = np.array([MV_y_TSS_RDO[y - 1, x + 1], MV_x_TSS_RDO[y - 1, x + 1]])
                else:
                    upper_right_block_MV = np.array([0, 0])
            
                MVp = np.round(np.median([upper_right_block_MV, upper_block_MV, left_block_MV], axis=0)).astype(np.int32)


                # Αρχικοποίηση κέντρου αναζήτησης από το MVp
                center_dy_RDO = MVp[0]
                center_dx_RDO = MVp[1]


                # Λουπα για τα 3 βηματα του Three steps search για ROD
                

                for step in [16, 8, 4]:

                    best_j_step = np.inf
                    best_dx_step = center_dx_RDO
                    best_dy_step = center_dy_RDO

                    for j_1 in [-1, 0, 1]:
                        for i in [-1, 0, 1]:


                            # Υπολογισμος μετατοπησης καθε αξονα
                            dx = center_dx_RDO + i * step
                            dy = center_dy_RDO + j_1 * step
                            
                            
                            # Περιορισμος στο παραθυρο +/-16
                            if abs(dx) > search_range or abs(dy) > search_range:
                                continue
                            
                            # Πραγματικες συντεταγμενες στο previous frame
                            previous_frame_block_coordinates_x = x * B + dx
                            previous_frame_block_coordinates_y = y * B + dy
                            
                            # Ελεγχος οριων frame
                            if (previous_frame_block_coordinates_y < 0 or previous_frame_block_coordinates_x < 0 or
                                previous_frame_block_coordinates_y + B > H or previous_frame_block_coordinates_x + B > W):
                                continue

                            previous_block_candidate = previous_frame[
                            previous_frame_block_coordinates_y:previous_frame_block_coordinates_y + B,
                            previous_frame_block_coordinates_x:previous_frame_block_coordinates_x + B
                            ]


                            # Υπολογισμος SAD
                            sad = np.sum(
                                np.abs(
                                    original_block.astype(np.int32) -
                                    previous_block_candidate.astype(np.int32)
                                )
                            )
                            # Υπολογισμος MVD και RDO
                            MVD[0] = dy - MVp[0]
                            
                            if MVD[0] > 0 :
                                k = 2 * MVD[0] - 1
                            else :
                                k = -2 * MVD[0]
                            
                            L_y = 2 * math.floor(math.log2(k + 1)) + 1
                            
                            # Υπολογισμος RDO , J = SAD + λ·R(MVD)
                            MVD[1] = dx - MVp[1]
                            
                            if MVD[1] > 0 :
                                k = 2 * MVD[1] - 1
                            else :
                                k = -2 * MVD[1]
                            
                            L_x = 2 * math.floor(math.log2(k + 1)) + 1
                            
                            
                            RDO = L_x + L_y

                            j = sad + lam * RDO

                            if j < best_j_step:
                                best_j_step = j
                                best_dx_step = dx
                                best_dy_step = dy

                    # Νεο κεντρο για το επομενο βημα
                    center_dx_RDO = best_dx_step
                    center_dy_RDO = best_dy_step

                
                            

                    

                MV_x_TSS_RDO[y, x] = center_dx_RDO
                MV_y_TSS_RDO[y, x] = center_dy_RDO
                dx = MV_x_TSS_RDO[y, x]
                dy = MV_y_TSS_RDO[y, x]
                # Motion Vector Differences
                MVD_x = dx - MVp[1]
                MVD_y = dy - MVp[0]

                # Bits για τις δύο συνιστώσες του MVD
                bits_intre_mvd[q, frame_pointer] += (
                    Ex_Golomp.exp_golomb_signed_length(MVD_x) +
                    Ex_Golomp.exp_golomb_signed_length(MVD_y)
                )
                
                # Aντιστάθμιση κίνησης
                predicted_frame_RDO[y * B:y * B + B, x * B:x * B + B] = previous_frame[y * B + dy : y * B + dy + B, x * B + dx : x * B + dx + B]


                # Μερος Δ DCT
                residual = original_block.astype(np.int32) - predicted_frame_RDO[y * B:y * B + B, x * B:x * B + B].astype(np.int32)
                
                # λουπα για τον υπολογισμο των 4ρων 4χ4 block DCT απο το 16Χ16 block που ειναι το residual
                A = DCT.create_DCT_matrix()
                for y_1 in range(0, B, 4):
                    for x_1 in range(0, B, 4):
                        residual_4x4 = residual[y_1 : y_1 + 4, x_1 : x_1 + 4]
                        dct_4X4 = A @ residual_4x4.astype(np.float64) @ A.T
                        dct_TSS[y_1 : y_1 + 4, x_1 : x_1 + 4] = dct_4X4

                    
                    

                
                


                #  ΚΒΑΝΤΟΠΟΙΗΣΗ
                
                K_residual = np.sign(dct_TSS/Qstep[q]) * np.floor(np.abs(dct_TSS/Qstep[q]) + 0.5)
                dequantized_dct_TSS = K_residual * Qstep[q]
                reconstructed_residual = np.zeros((B, B), dtype=np.float64)
                triples = []
                # ZIG ZAG
                for y_2 in range(0, B, 4):
                    for x_2 in range(0, B, 4):
    
                        block = K_residual[y_2:y_2+4, x_2:x_2+4]
                        zigzag_ALL = np.array([
                            block[i, j] 
                            for i, j in zigzag_positions
                        ])
                        rll_symbols = Run_Level_Last.run_level_last(zigzag_ALL)
                        triples.append(rll_symbols)
                        # Bits των συντελεστών
                        bits_triple[q, frame_pointer] += sum(
                            Ex_Golomp.exp_golomb_triple_length(symbol)
                            for symbol in rll_symbols
                        )
                        # Coded block flag: 1 bit για κάθε block 4x4
                        bits_cbf[q, frame_pointer] += 1
                run_level_last_all.append(triples)

                            
                           

                
                
                
                


                # Reconstructed_frame
                for y_1 in range(0, B, 4):
                    for x_1 in range(0, B, 4):
                        K_residual_4x4 = dequantized_dct_TSS[y_1 : y_1 + 4, x_1 : x_1 + 4]
                        reconstructed_residual_4X4 = A.T @ K_residual_4x4 @ A
                        reconstructed_residual[y_1 : y_1 + 4, x_1 : x_1 + 4] = reconstructed_residual_4X4


                # Μετατροπή του reconstructed residual σε ακέραιες τιμές
                reconstructed_residual = np.rint(
                    reconstructed_residual
                ).astype(np.int32)

                # Προσθήκη του reconstructed residual στο predicted block
                reconstructed_block = np.clip(
                    predicted_frame_RDO[y * B : y * B + B, x * B : x * B + B].astype(np.int32) + reconstructed_residual,
                    0,
                    255
                ).astype(np.uint8)


                # Αποθήκευση στο reconstructed frame του αντίστοιχου Qstep
                reconstructed_frame_all_Qstep[
                    q,
                    y * B : y * B + B,
                    x * B : x * B + B
                ] = reconstructed_block

            


                if print_counter < 5:
            
                    print("Three Step Search\n\n\n")
                    print_counter += 1
                    # Μετρήσεις ενέργειας
                    original_frame_energy = np.sum(original_block.astype(np.int32) ** 2)
                    residuals_energy = np.sum(residual ** 2)
                    dct_energy = np.sum(dct_TSS ** 2)
            
            
            
            
                    energy_first4_original = 0
                    energy_total_original = 0
            
                    energy_first4_residual = 0
                    energy_total_residual = 0
            
                    # Εξετάζουμε τα δεκαέξι blocks 4x4
                    for y_1 in range(0, B, 4):
                        for x_1 in range(0, B, 4):
            
                            # Original block 4x4
                            original_4x4 = original_block[
                                y_1:y_1+4, x_1:x_1+4
                            ].astype(np.float64)
            
                            dct_original = A @ original_4x4 @ A.T
            
                            zigzag_original = np.array([
                                dct_original[i, j] ** 2
                                for i, j in zigzag_positions
                            ])
            
                            energy_first4_original += np.sum(zigzag_original[:4])
                            energy_total_original += np.sum(zigzag_original)
            
                            # Residual block 4x4
                            dct_residual = dct_TSS[
                                y_1:y_1+4, x_1:x_1+4
                            ]
            
                            zigzag_residual = np.array([
                                dct_residual[i, j] ** 2
                                for i, j in zigzag_positions
                            ])
            
                            energy_first4_residual += np.sum(zigzag_residual[:4])
                            energy_total_residual += np.sum(zigzag_residual)
            
                    percentage_original = (
                        energy_first4_original / energy_total_original
                    ) * 100
            
                    percentage_residual = (
                        energy_first4_residual / energy_total_residual
                    ) * 100
            
                    print("The percentage of the energy of the first 4 coefficients in zig-zag order for the block", print_counter - 1, "on frame 1 with dct of the original frame is :", percentage_original, "\n\n")
            
            
                    print("The percentage of the energy of the first 4 coefficients in zig-zag order for the block", print_counter - 1, "on frame 1 with dct of the original frame is :", percentage_residual, "\n\n")
            
                    print("Residual energy:", np.sum(residual.astype(np.float64) ** 2))
                    print("DCT energy:", np.sum(dct_TSS.astype(np.float64) ** 2))


        reconstructed_frames_array[q, frame_pointer] = reconstructed_frame_all_Qstep[q]
        run_level_last_all_Frames_Qstep[q].append(run_level_last_all) 




#                       ENTROPY
for q in range(len(Qstep)):
    print("\n\nFor Qstep =", Qstep[q], "\n\n\n")
    # Μετράμε τις εμφανίσεις
    counter =  Counter(Flatten_tuples.flatten_triples(run_level_last_all_Frames_Qstep[q]))

    # Συνολικός αριθμός συμβόλων
    N = sum(counter.values())

    # Υπολογισμός πιθανοτήτων
    probabilities = {
        symbol: count / N
        for symbol, count in counter.items()
    }

    # Εμπειρική εντροπία
    H_1 = -sum(
        p * np.log2(p)
        for p in probabilities.values()
    )
    print("Entropy is :", H_1, "\n\n")


    # Huffman 
    codes = Huffman.huffman_code(probabilities)

    average_huffman = sum(
    probabilities[symbol] * len(codes[symbol])
    for symbol in probabilities
)
    if print_counter_2 < 1:
        print_counter_2 += 1
        print("Huffman codes:")
        for symbol, code in codes.items():
            print(symbol, ":", code)
    print("Average huffman code length :", average_huffman)
    




    average_exp_golomb = sum(
            probabilities[symbol] *
            Ex_Golomp.exp_golomb_triple_length(symbol)
            for symbol in probabilities
        )

    print("Average Exp-Golomb length:", average_exp_golomb)




average_bits_per_frame = np.zeros((len(Qstep)), dtype=np.float64)


total_bits_per_frame = (
    bits_triple +
    bits_cbf +
    bits_intre_mvd +
    bits_intra
)

for q in range(len(Qstep)):
    print("\nQstep =", Qstep[q])
    average_bits_per_frame[q] = np.mean(total_bits_per_frame[q])
    
    







# Πίνακες για τα αποτελέσματα κάθε Qstep
average_psnr = np.zeros(len(Qstep))


num_processed_frames = 11

for q in range(len(Qstep)):

    psnr_frames = []

    for f in range(num_processed_frames):

        # Αρχικό frame
        original = frames[f].astype(np.float64)

        # Ανακατασκευασμένο frame για το συγκεκριμένο Qstep
        reconstructed = reconstructed_frames_array[q, f].astype(np.float64)

        # Υπολογισμός MSE
        mse = np.mean((original - reconstructed) ** 2)

        # Υπολογισμός PSNR
        if mse == 0:
            psnr = float('inf')
        else:
            psnr = 10 * np.log10((255 ** 2) / mse)

        psnr_frames.append(psnr)

    # Μέσο PSNR για τα 11 frames
    average_psnr[q] = np.mean(psnr_frames)

    


# Εκτύπωση αποτελεσμάτων
print("\nRate-Distortion Results\n")

for q in range(len(Qstep)):
    print(
        "Qstep:", Qstep[q],
        "| Average bits/frame:", average_bits_per_frame[q],
        "| Average PSNR:", average_psnr[q], "dB"
    )






# #############################################################Ξανατρεχει ο κωδικοποιητης χρησιμοποιοντας των πρωσωρινο κβαντιστη##############################################


import numpy as np
from scipy.ndimage import zoom
import math
import matplotlib.pyplot as plt
import DCT
import Run_Level_Last
import Flatten_tuples
import Huffman
import Ex_Golomp
from collections import Counter

zigzag_positions = [
    (0,0),
    (0,1), (1,0),
    (2,0), (1,1), (0,2),
    (0,3), (1,2), (2,1), (3,0),
    (3,1), (2,2), (1,3),
    (2,3), (3,2),
    (3,3)
]
Qstep = [ 4, 8, 16, 32]
# λιστα με ολα τα run level last ολων των frames για καθε Qstep ωστε να υπολογισω την entropy 
run_level_last_all_Frames_Qstep = [[] for _ in Qstep]
W, H = 352, 288  # Βασικές παραμέτροι της εικόνας (CIF)
frame_size_4_2_0 = int(1.5 * W * H)# 152.064 bytes για YUV 4:2:0
frame_size_4_2_2 = int(2 * W * H)  # 202.752  bytes για YUV 4:2:2
frame_size_4_4_4 = int(3 * W * H)  # 304.128  bytes για YUV 4:4:4
raw_data = np.fromfile("mobile_cif.yuv", dtype=np.uint8)
bit_rate = (frame_size_4_2_0 * 30 * 8 )*(1/1000000) # 36.495.360 bits/sec frame x number_of_frames x numbers_of_bits_to_equal_byte/10^-6 ,bit rate για 4:2:0 για 30 fps


f0 = raw_data[0:frame_size_4_2_0] # Φτιάχνω εναν μονοδιαστατο πινακα που περιεχει τα bytes του πρωτου frame

y_size = W * H  # το μεγεθως των bytes που ανιστοιχουν στο κανάλι φωτεινότητας Y
uv_size = (W // 2) * (H // 2) # το μεγεθως των bytes που ανιστοιχουν σε κάθε επίπεδο χρώματος U = V


# ΜΕΡΟΣ Β




num_frames = len(raw_data) // frame_size_4_2_0 # Βρίσκω τον αριθμό των frames
raw_frames = raw_data.reshape(num_frames, frame_size_4_2_0) # Φτιάχνω έναν δισδιάστατο πίνακα με γραμμές τον αριθμό των frames και στείλες τα bytes τους
frames = raw_frames[:, :y_size].reshape(num_frames, H, W) # Φτιάχνω έναν τρισδιάστατο πινακα ο οποιος περιεχει μονο το Υ στοιχειο απο καθε frame
number_of_blocks = (W * H) // 16

B = 4 # Block size
DCT_BLOCK_SIZE = 4

# Frames και blocks της original εικονας τα οποια χρησιμοποιουμαι για να υπολογησουμε το SAD
original_current_frame = frames[0]
original_block = np.zeros((4, 4), dtype=np.uint8)

# Ειναι Frames και blocks τα οποια περιεχουν τα ανακατασκευασμενα bytes της εικονας απο πρωιγουμενα frames και blocks και Qsteps ωστε να γινει η προβλεψη οπως θα την κανει ο decoder
reconstructed_frames_array_temporary = np.zeros((len(Qstep), num_frames,  H, W), dtype=np.uint8)
reconstructed_frame_all_Qstep_temporary = np.zeros((len(Qstep), H, W), dtype=np.uint8)
reconstructed_block = np.zeros((4, 4), dtype=np.uint8)

# Εδω ειναι οι block τα οποια προβλεψαν οι διαφορες μεθοδοι για intra προβλεψη 
Vertical_predicted_block = np.zeros((4, 4), dtype=np.uint8)
Horizontal_predicted_block = np.zeros((4, 4), dtype=np.uint8)
DC_predicted_block = np.zeros((4, 4), dtype=np.uint8)
predicted_frame = np.zeros((H, W), dtype=np.uint8)

# Σε περιπτωση που ειμαστε εκτος οριων 
out_of_bounds = np.zeros((4), dtype=np.uint8)
out_of_bounds[:] = 128

# Tα γειτονικα pixels που χρησιμοποιουμαι για την προβλεψη 
top = np.zeros((4), dtype=np.uint8)
left = np.zeros((4), dtype=np.uint8)





# Αρχηκοποιηση ενεργειας
residuals_energy = 0
original_block_energy = 0
centered_frame_energy = 0
centered_block = np.zeros((4,4), dtype=np.int32)

# Αρχηκοποιηση τιμων για worst prediction
Worst_original_block = np.zeros((4,4), dtype=np.uint8)
Worst_original_block_position = np.zeros((2), dtype=np.int32)
Worst_original_block_predictions = {"Vertical": np.zeros((4, 4), dtype=np.uint8),"Horizontal": np.zeros((4, 4), dtype=np.uint8),"DC": np.zeros((4, 4), dtype=np.uint8)}
worst_sad_frame = 0
triples_intra = [[] for _ in Qstep]
triples = []


zigzag_energy = np.zeros((4,4), dtype=np.int32)



# αρχικοποιησεις για τα bits που θα χριαστουν να σταλουν
num_encoded_frames = 11  # Frame 0 έως Frame 10

bits_triple_temporary = np.zeros((len(Qstep), num_encoded_frames), dtype=np.int64)
bits_cbf_temporary   = np.zeros((len(Qstep), num_encoded_frames), dtype=np.int64)
bits_intra_temporary  = np.zeros((len(Qstep), num_encoded_frames), dtype=np.int64)
bits_intre_mvd_temporary   = np.zeros((len(Qstep), num_encoded_frames), dtype=np.int64)

frame_pointer = 0

# Frame 0
# Intra 4X4 

# λουπα για καθε Qstep
for q in range(len(Qstep)):
    # λουπα για την προβλεψη καθε block ενως frame 
    for y in range(0, H, B):
        for x in range(0, W, B):
            
            # mode : vertical
            original_block = original_current_frame[y:y+4, x:x+4]
            if y == 0:
                Vertical_predicted_block[:B, :B] = 128
            else:
                Vertical_predicted_block[:B, :B] = reconstructed_frame_all_Qstep_temporary[q, y-1, x:x+B]

            # mode : Horizontal
            if x == 0:
                Horizontal_predicted_block[:B, :B] = 128
            else:
                Horizontal_predicted_block[:B, :B] = reconstructed_frame_all_Qstep_temporary[q, y:y+B, x-1].reshape(B, 1)

            # mode : DC
            if y == 0:
                top = out_of_bounds.astype(np.int32)
            else: 
                top = reconstructed_frame_all_Qstep_temporary[q, y-1, x:x+B].astype(np.int32)
            if x == 0:
                left = out_of_bounds.astype(np.int32) 
            else:
                left = reconstructed_frame_all_Qstep_temporary[q, y:y+B, x-1].astype(np.int32)

            # Ενώνουμε τους 4 πάνω και τους 4 αριστερούς γείτονες
            DC = np.mean(np.concatenate((top, left)))
            DC_predicted_block[:B, :B] = DC.astype(np.uint8)
            
            
            
            # SAD
            sad_vertical = np.sum(np.abs(original_block.astype(np.int32) - Vertical_predicted_block.astype(np.int32)))
            sad_horizontal = np.sum(np.abs(original_block.astype(np.int32) - Horizontal_predicted_block.astype(np.int32)))
            sad_DC = np.sum(np.abs(original_block.astype(np.int32) - DC_predicted_block.astype(np.int32)))
            sads = {"Vertical": sad_vertical,"Horizontal": sad_horizontal,"DC": sad_DC}

            best_mode = min(sads, key=sads.get)
            
            

            # Predicted_frame
            if best_mode == "Vertical":
                predicted_frame[y:y+B, x:x+B] = Vertical_predicted_block
            elif best_mode == "Horizontal":
                predicted_frame[y:y+B, x:x+B] = Horizontal_predicted_block
            else :
                predicted_frame[y:y+B, x:x+B] = DC_predicted_block
            
            



            # Μερος Δ DCT, κβαντοποιηση, run level

            residual = original_block.astype(np.int32) - predicted_frame[y:y+B, x:x+B].astype(np.int32)

            
            

            
            
            
            # Reconstructed_frame, ΚΒΑΝΤΟΠΟΙΗΣΗ, υπολογισμος run level last για καθε block
           
            triples = []
            # κβαντοποιηση
            K_residual = np.sign(residual/Qstep[q]) * np.floor(np.abs(residual/Qstep[q]) + 0.5)
            # αποκωδικοποιηση 
            dequantized_residual = K_residual * Qstep[q]
            reconstructed_residual = dequantized_residual
            reconstructed_block = np.clip(predicted_frame[y:y+B, x:x+B].astype(np.int32) + reconstructed_residual,0,255).astype(np.uint8)
            reconstructed_frame_all_Qstep_temporary[q, y:y+4, x:x+4] = reconstructed_block
            
            # run level last
            zigzag_ = np.array([
                K_residual[i, j] 
                for i, j in zigzag_positions
            ])
            triples.append(Run_Level_Last.run_level_last(zigzag_))
            rll_symbols = Run_Level_Last.run_level_last(zigzag_)
            triples_intra[q].append(triples)
            
            # Bits των συντελεστών
            bits_triple_temporary[q, 0] += sum(
                Ex_Golomp.exp_golomb_triple_length(symbol)
                for symbol in rll_symbols
            )

            # Coded block flag: 1 bit για το συγκεκριμένο 4x4
            bits_cbf_temporary[q, 0] += 1

            # Intra mode: 2 bits για το συγκεκριμένο 4x4
            bits_intra_temporary[q, 0] += 2
        
        
        

            
for q in range(len(Qstep)):
    # Entropy
    run_level_last_all_Frames_Qstep[q].append(triples_intra[q])
    reconstructed_frames_array_temporary[q, frame_pointer] = reconstructed_frame_all_Qstep_temporary[q]

    


   










  


 

triples = []
lam = 12

# λουπα για την κωδικοποιηση των 10 πρωτον frames για καθε Qstep
for q in range(len(Qstep)):
    frame_pointer = 0
    # Μαζευει τις τριαδες καθε frame για ενα Qstep
    run_level_last_all = []
   
    
   
    # λουπα για καθε frame
    for i_1 in range(10) :
        
        
        zigzag_ALL = np.zeros((4), dtype=np.int32)
        frame_pointer += 1
        predicted_frame_RDO = np.zeros((H, W), dtype=np.uint8)
        reconstructed_frame = np.zeros((H, W), dtype=np.uint8)
        B = 16


        # RDO αρχικοποιησεις
        MVp = np.zeros((2), dtype=np.int32)
        L_y = 0
        L_x = 0
        search_range = 16

        previous_frame = reconstructed_frames_array_temporary[q, frame_pointer - 1]
        original_current_frame = frames[frame_pointer]

        # Numer of blocks ανα αξονα
        num_blocks_y = H // B
        num_blocks_x = W // B

        # Σε αυτους τους πινακες θα αποθηκευουμε MV για καθε block για καθε αξονα 
        MV_x_FS_SAD = np.zeros((num_blocks_y, num_blocks_x), dtype=np.int32)
        MV_y_FS_SAD = np.zeros((num_blocks_y, num_blocks_x), dtype=np.int32)


        # Σε αυτων τον πινακα θα αποθηκευουμε MV για καθε block για καθε αξονα για καθε λ


        MV_x_FS_RDO = np.zeros((num_blocks_y, num_blocks_x), dtype=np.int32)
        MV_y_FS_RDO = np.zeros((num_blocks_y, num_blocks_x), dtype=np.int32)


        # Blocks για υπολογισμο του RDO
        upper_block_MV = np.zeros((2), dtype=np.int32)
        left_block_MV = np.zeros((2), dtype=np.int32)
        upper_right_block_MV = np.zeros((2), dtype=np.int32)
        MVD = np.zeros((2), dtype=np.int32)

        # Πινακας για να μετραμε τα sads
        sad_count = 0 




        #
        previous_frame_block_coordinates_x = 0
        previous_frame_block_coordinates_y = 0

        

        


                    

        # Three Step Search

    
        # Blocks για υπολογισμο του RDO
        upper_block_MV = np.zeros((2), dtype=np.int32)
        left_block_MV = np.zeros((2), dtype=np.int32)
        upper_right_block_MV = np.zeros((2), dtype=np.int32)
        MVD = np.zeros((2), dtype=np.int32)

        dct_TSS = np.zeros((16, 16), dtype=np.float128)

        
        best_j = np.inf
        center_dx = 0
        center_dy = 0
        #  κεντρο 
        center_dx_RDO = 0
        center_dy_RDO = 0


        # Σε αυτων τον πινακα θα αποθηκευουμε MV για καθε block 
        MV_x_TSS_RDO = np.zeros((num_blocks_y, num_blocks_x), dtype=np.int32)
        MV_y_TSS_RDO = np.zeros((num_blocks_y, num_blocks_x), dtype=np.int32)


        sad_count = 0
        predicted_frame_SAD = np.zeros((H, W), dtype=np.uint8)


        residuals_energy = 0
        original_frame_energy = 0
        dct_energy = 0
        # Επανάληψη σε όλα τα blocks του current frame
        for y in range(num_blocks_y):
            for x in range(num_blocks_x):
                run_level_last = []
                reconstructed_block = np.zeros((B, B), dtype=np.int32)
                original_block = original_current_frame[y * B : y * B + B, x * B : x * B + B]
                center_dx = 0
                center_dy = 0


                # Αρχικοποιω μια μεταβλητη που περιεχει το καλυτερο SAD και μια αλλη για την θεση του block
                best_sad = np.inf
                best_sad_position = np.zeros((2), dtype=np.int32)

                best_j = np.inf

                best_j_position = np.zeros((1, 2), dtype=np.int32)
                
                # Υπολογιζω το MVp
                if y > 0:
                    upper_block_MV = np.array([MV_y_TSS_RDO[y - 1, x], MV_x_TSS_RDO[y - 1, x]])
                else:
                    upper_block_MV = np.array([0, 0])
                
                if x > 0:
                    left_block_MV = np.array([MV_y_TSS_RDO[y, x - 1], MV_x_TSS_RDO[y, x - 1]])
                else:
                    left_block_MV = np.array([0, 0])
                
                if y > 0 and x < num_blocks_x - 1 :
                    upper_right_block_MV = np.array([MV_y_TSS_RDO[y - 1, x + 1], MV_x_TSS_RDO[y - 1, x + 1]])
                else:
                    upper_right_block_MV = np.array([0, 0])
            
                MVp = np.round(np.median([upper_right_block_MV, upper_block_MV, left_block_MV], axis=0)).astype(np.int32)


                # Αρχικοποίηση κέντρου αναζήτησης από το MVp
                center_dy_RDO = MVp[0]
                center_dx_RDO = MVp[1]


                # Λουπα για τα 3 βηματα του Three steps search για ROD
                

                for step in [16, 8, 4]:

                    best_j_step = np.inf
                    best_dx_step = center_dx_RDO
                    best_dy_step = center_dy_RDO

                    for j_1 in [-1, 0, 1]:
                        for i in [-1, 0, 1]:


                            # Υπολογισμος μετατοπησης καθε αξονα
                            dx = center_dx_RDO + i * step
                            dy = center_dy_RDO + j_1 * step
                            
                            
                            # Περιορισμος στο παραθυρο +/-16
                            if abs(dx) > search_range or abs(dy) > search_range:
                                continue
                            
                            # Πραγματικες συντεταγμενες στο previous frame
                            previous_frame_block_coordinates_x = x * B + dx
                            previous_frame_block_coordinates_y = y * B + dy
                            
                            # Ελεγχος οριων frame
                            if (previous_frame_block_coordinates_y < 0 or previous_frame_block_coordinates_x < 0 or
                                previous_frame_block_coordinates_y + B > H or previous_frame_block_coordinates_x + B > W):
                                continue

                            previous_block_candidate = previous_frame[
                            previous_frame_block_coordinates_y:previous_frame_block_coordinates_y + B,
                            previous_frame_block_coordinates_x:previous_frame_block_coordinates_x + B
                            ]


                            # Υπολογισμος SAD
                            sad = np.sum(
                                np.abs(
                                    original_block.astype(np.int32) -
                                    previous_block_candidate.astype(np.int32)
                                )
                            )
                            # Υπολογισμος MVD και RDO
                            MVD[0] = dy - MVp[0]
                            
                            if MVD[0] > 0 :
                                k = 2 * MVD[0] - 1
                            else :
                                k = -2 * MVD[0]
                            
                            L_y = 2 * math.floor(math.log2(k + 1)) + 1
                            
                            # Υπολογισμος RDO , J = SAD + λ·R(MVD)
                            MVD[1] = dx - MVp[1]
                            
                            if MVD[1] > 0 :
                                k = 2 * MVD[1] - 1
                            else :
                                k = -2 * MVD[1]
                            
                            L_x = 2 * math.floor(math.log2(k + 1)) + 1
                            
                            
                            RDO = L_x + L_y

                            j = sad + lam * RDO

                            if j < best_j_step:
                                best_j_step = j
                                best_dx_step = dx
                                best_dy_step = dy

                    # Νεο κεντρο για το επομενο βημα
                    center_dx_RDO = best_dx_step
                    center_dy_RDO = best_dy_step

                
                            

                    

                MV_x_TSS_RDO[y, x] = center_dx_RDO
                MV_y_TSS_RDO[y, x] = center_dy_RDO
                dx = MV_x_TSS_RDO[y, x]
                dy = MV_y_TSS_RDO[y, x]
                # Motion Vector Differences
                MVD_x = dx - MVp[1]
                MVD_y = dy - MVp[0]

                # Bits για τις δύο συνιστώσες του MVD
                bits_intre_mvd_temporary[q, frame_pointer] += (
                    Ex_Golomp.exp_golomb_signed_length(MVD_x) +
                    Ex_Golomp.exp_golomb_signed_length(MVD_y)
                )
                
                # Aντιστάθμιση κίνησης
                predicted_frame_RDO[y * B:y * B + B, x * B:x * B + B] = previous_frame[y * B + dy : y * B + dy + B, x * B + dx : x * B + dx + B]


                # Μερος Δ DCT
                residual = original_block.astype(np.int32) - predicted_frame_RDO[y * B:y * B + B, x * B:x * B + B].astype(np.int32)
                
                # λουπα για τον υπολογισμο των 4ρων 4χ4 block DCT απο το 16Χ16 block που ειναι το residual
                A = DCT.create_DCT_matrix()
                for y_1 in range(0, B, 4):
                    for x_1 in range(0, B, 4):
                        residual_4x4 = residual[y_1 : y_1 + 4, x_1 : x_1 + 4]
                        dct_4X4 = A @ residual_4x4.astype(np.float64) @ A.T
                        dct_TSS[y_1 : y_1 + 4, x_1 : x_1 + 4] = dct_4X4

                    
                    

                
                


                #  ΚΒΑΝΤΟΠΟΙΗΣΗ
                
                K_residual = np.sign(dct_TSS/Qstep[q]) * np.floor(np.abs(dct_TSS/Qstep[q]) + 0.5)
                dequantized_dct_TSS = K_residual * Qstep[q]
                reconstructed_residual = np.zeros((B, B), dtype=np.float64)
                triples = []
                # ZIG ZAG
                for y_2 in range(0, B, 4):
                    for x_2 in range(0, B, 4):
    
                        block = K_residual[y_2:y_2+4, x_2:x_2+4]
                        zigzag_ALL = np.array([
                            block[i, j] 
                            for i, j in zigzag_positions
                        ])
                        rll_symbols = Run_Level_Last.run_level_last(zigzag_ALL)
                        triples.append(rll_symbols)
                        # Bits των συντελεστών
                        bits_triple_temporary[q, frame_pointer] += sum(
                            Ex_Golomp.exp_golomb_triple_length(symbol)
                            for symbol in rll_symbols
                        )
                        # Coded block flag: 1 bit για κάθε block 4x4
                        bits_cbf_temporary[q, frame_pointer] += 1
                run_level_last_all.append(triples)

                            
                           

                
                
                
                


                # Reconstructed_frame
                for y_1 in range(0, B, 4):
                    for x_1 in range(0, B, 4):
                        K_residual_4x4 = dequantized_dct_TSS[y_1 : y_1 + 4, x_1 : x_1 + 4]
                        reconstructed_residual_4X4 = A.T @ K_residual_4x4 @ A
                        reconstructed_residual[y_1 : y_1 + 4, x_1 : x_1 + 4] = reconstructed_residual_4X4


                # Μετατροπή του reconstructed residual σε ακέραιες τιμές
                reconstructed_residual = np.rint(
                    reconstructed_residual
                ).astype(np.int32)

                # Προσθήκη του reconstructed residual στο predicted block
                reconstructed_block = np.clip(
                    predicted_frame_RDO[y * B : y * B + B, x * B : x * B + B].astype(np.int32) + reconstructed_residual,
                    0,
                    255
                ).astype(np.uint8)


                # Αποθήκευση στο reconstructed frame του αντίστοιχου Qstep
                reconstructed_frame_all_Qstep_temporary[
                    q,
                    y * B : y * B + B,
                    x * B : x * B + B
                ] = reconstructed_block

            


               
                   

        reconstructed_frames_array_temporary[q, frame_pointer] = reconstructed_frame_all_Qstep_temporary[q]
        run_level_last_all_Frames_Qstep[q].append(run_level_last_all) 




#                       ENTROPY
for q in range(len(Qstep)):
    
    # Μετράμε τις εμφανίσεις
    counter =  Counter(Flatten_tuples.flatten_triples(run_level_last_all_Frames_Qstep[q]))

    # Συνολικός αριθμός συμβόλων
    N = sum(counter.values())

    # Υπολογισμός πιθανοτήτων
    probabilities = {
        symbol: count / N
        for symbol, count in counter.items()
    }

    # Εμπειρική εντροπία
    H_1_temp = -sum(
        p * np.log2(p)
        for p in probabilities.values()
    )
   

    # Huffman 
    codes = Huffman.huffman_code(probabilities)

    average_huffman = sum(
    probabilities[symbol] * len(codes[symbol])
    for symbol in probabilities
)
    if print_counter_2 < 1:
        print_counter_2 += 1
        print("Huffman codes:")
        for symbol, code in codes.items():
            print(symbol, ":", code)
    
    




    average_exp_golomb = sum(
            probabilities[symbol] *
            Ex_Golomp.exp_golomb_triple_length(symbol)
            for symbol in probabilities
        )

    print("Average Exp-Golomb length:", average_exp_golomb)




average_bits_per_frame_temp = np.zeros((len(Qstep)), dtype=np.float64)


total_bits_per_frame_temp = (
    bits_triple_temporary +
    bits_cbf_temporary +
    bits_intre_mvd_temporary +
    bits_intra_temporary
)

for q in range(len(Qstep)):
   
    average_bits_per_frame_temp[q] = np.mean(total_bits_per_frame_temp[q])
    
    







# Πίνακες για τα αποτελέσματα κάθε Qstep
average_psnr_temp = np.zeros(len(Qstep))


num_processed_frames = 11

for q in range(len(Qstep)):

    psnr_frames = []

    for f in range(num_processed_frames):

        # Αρχικό frame
        original = frames[f].astype(np.float64)

        # Ανακατασκευασμένο frame για το συγκεκριμένο Qstep
        reconstructed = reconstructed_frames_array_temporary[q, f].astype(np.float64)

        # Υπολογισμός MSE
        mse = np.mean((original - reconstructed) ** 2)

        # Υπολογισμός PSNR
        if mse == 0:
            psnr = float('inf')
        else:
            psnr = 10 * np.log10((255 ** 2) / mse)

        psnr_frames.append(psnr)

    # Μέσο PSNR για τα 11 frames
    average_psnr_temp[q] = np.mean(psnr_frames)

    


























# Σχεδίαση καμπυλών Rate-Distortion
plt.figure(figsize=(8, 6))

# Πραγματικός κβαντιστής (DCT)
plt.plot(
    average_bits_per_frame,
    average_psnr,
    marker='o',
    linestyle='-',
    label='DCT Quantizer'
)

# Προσωρινός κβαντιστής (Pixel-domain)
plt.plot(
    average_bits_per_frame_temp,
    average_psnr_temp,
    marker='s',
    linestyle='--',
    label='Temporary Quantizer'
)


# Αναγραφή Qstep για τον πραγματικό κβαντιστή
for q in range(len(Qstep)):
    plt.annotate(
        f"Qstep = {Qstep[q]}",
        (average_bits_per_frame[q], average_psnr[q]),
        xytext=(5, 8),
        textcoords="offset points"
    )


# Αναγραφή Qstep για τον προσωρινό κβαντιστή
for q in range(len(Qstep)):
    plt.annotate(
        f"Qstep = {Qstep[q]}",
        (average_bits_per_frame_temp[q], average_psnr_temp[q]),
        xytext=(5, -12),
        textcoords="offset points"
    )


plt.xlabel("Average bits per frame")
plt.ylabel("Average PSNR (dB)")
plt.title("Rate-Distortion Comparison")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()