import numpy as np
from scipy.ndimage import zoom
import math
import time
import matplotlib.pyplot as plt
import DCT
# Μέρος Α

#   Α1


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
Qstep = 8 # Tο βήμα του προσωρινού κβαντιστή

# Frames και blocks της original εικονας τα οποια χρησιμοποιουμαι για να υπολογησουμε το SAD
original_current_frame = frames[0]
original_block = np.zeros((4, 4), dtype=np.uint8)

# Ειναι Frames και blocks τα οποια περιεχουν τα ανακατασκευασμενα bytes της εικονας απο πρωιγουμενα frames και blocks τα οποια εχει υπολογησει ο προσωρινός κβαντιστής
reconstructed_frames_array = np.zeros((num_frames,  H, W), dtype=np.uint8)
reconstructed_frame = np.zeros((H, W), dtype=np.uint8)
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
original_frame_energy = 0
centered_frame_energy = 0
centered_block = np.zeros((4,4), dtype=np.int32)

# Αρχηκοποιηση τιμων για worst prediction
Worst_original_block = np.zeros((4,4), dtype=np.uint8)
Worst_original_block_position = np.zeros((2), dtype=np.int32)
Worst_original_block_predictions = {"Vertical": np.zeros((4, 4), dtype=np.uint8),"Horizontal": np.zeros((4, 4), dtype=np.uint8),"DC": np.zeros((4, 4), dtype=np.uint8)}
worst_sad_frame = 0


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


frame_pointer = 0
print_counter = 0
# Frame 0
# Intra 4X4 
print("\n\n Intra prediction of the first frame\n\n")
for y in range(0, H, B):
    for x in range(0, W, B):
        # mode : vertical
        original_block = original_current_frame[y:y+4, x:x+4]
        if y == 0:
            Vertical_predicted_block[:B, :B] = 128
        else:
            Vertical_predicted_block[:B, :B] = reconstructed_frame[y-1, x:x+B]

        # mode : Horizontal
        if x == 0:
            Horizontal_predicted_block[:B, :B] = 128
        else:
            Horizontal_predicted_block[:B, :B] = reconstructed_frame[y:y+B, x-1].reshape(B, 1)

        # mode : DC
        if y == 0:
            top = out_of_bounds.astype(np.int32)
        else: 
            top = reconstructed_frame[y-1, x:x+B].astype(np.int32)
        if x == 0:
            left = out_of_bounds.astype(np.int32) 
        else:
            left = reconstructed_frame[y:y+B, x-1].astype(np.int32)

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


        # Ευρεση χειροτερου prediction
        worst_sad = max(sad_DC, sad_horizontal, sad_vertical)
        if worst_sad > worst_sad_frame :
            Worst_original_block = original_block
            Worst_original_block_position[:] = y, x
            Worst_original_block_predictions["Vertical"] = Vertical_predicted_block
            Worst_original_block_predictions["Horizontal"] = Horizontal_predicted_block
            Worst_original_block_predictions["DC"] = DC_predicted_block

        

        # Predicted_frame
        if best_mode == "Vertical":
            predicted_frame[y:y+B, x:x+B] = Vertical_predicted_block
        elif best_mode == "Horizontal":
            predicted_frame[y:y+B, x:x+B] = Horizontal_predicted_block
        else :
            predicted_frame[y:y+B, x:x+B] = DC_predicted_block
        

        # Reconstructed_frame, προσορινος κβαντιστης
        residual = original_block.astype(np.int32) - predicted_frame[y:y+B, x:x+B].astype(np.int32)
        K_residual = Qstep * np.sign(residual/Qstep) * np.floor(np.abs(residual/Qstep) + 0.5)
        reconstructed_block = np.clip(predicted_frame[y:y+B, x:x+B].astype(np.int32) + K_residual,0,255).astype(np.uint8)
        reconstructed_frame[y:y+4, x:x+4] = reconstructed_block

        # Μερος Δ DCT

        A = DCT.create_DCT_matrix()
        dct = A @ residual @ A.T


        if print_counter < 5:
            print_counter += 1
            # Μετρήσεις ενέργειας
            original_frame_energy += np.sum(original_block.astype(np.int32) ** 2)
            residuals_energy = np.sum(residual ** 2)
            dct_energy = np.sum(dct ** 2)
            mean_value = np.mean(original_block)
            
            # Υπολογισμος ενέργεια των συντελεστων DCT
            zigzag_energy = np.array([dct[i, j] ** 2 for i, j in zigzag_positions])
            
            dct_original = A @ original_block[0:4] @ A.T
            zigzag_energy_original = np.array([dct[i, j] ** 2 for i, j in zigzag_positions])
            dct_energy_original = np.sum(dct ** 2)
            print("The percentage of the energy of the first 4 coefficients in zig-zag order for the block", print_counter - 1, "on frame 0 with dct of the original frame is :", (np.sum(zigzag_energy_original[:4]) / dct_energy_original) * 100, "\n\n")
            
            print("The percentage of the energy of the first 4 coefficients in zig-zag order for the block", print_counter - 1, "on frame 0 with dct of the residual is :", (np.sum(zigzag_energy[:4]) / dct_energy) * 100, "\n\n")
            
            print("Residual energy :", residuals_energy,"DCT energy :", dct_energy ,"\n\n")

reconstructed_frames_array[frame_pointer] = reconstructed_frame







  



# Μερος Γ 



# λ values

lam = 12


for i_1 in range(10) :
    print("Loop counter", i_1)
    loop_counter = 0
    
    frame_pointer += 1
    best_j_position = np.zeros(2, dtype=np.int32)
    predicted_frame_RDO = np.zeros((H, W), dtype=np.uint8)
    reconstructed_frame = np.zeros((H, W), dtype=np.uint8)
    B = 16


    # RDO αρχικοποιησεις
    MVp = np.zeros((2), dtype=np.int32)
    L_y = 0
    L_x = 0
    search_range = 16

    previous_frame = reconstructed_frames_array[frame_pointer - 1]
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

    # Αρχη μετρηση χρονου για full search
    start = time.perf_counter()


    # FULL SEARCH


    # Επανάληψη σε όλα τα blocks του current frame
    for y in range(num_blocks_y):
        for x in range(num_blocks_x):
            original_block = original_current_frame[y * B : y * B + B, x * B : x * B + B]
            # Αρχικοποιω μια μεταβλητη που περιεχει το καλυτερο SAD και μια αλλη για την θεση του block
            best_sad = np.inf
            best_sad_position = np.zeros((2), dtype=np.int32)
            best_j = np.inf
            # Υπολογιζω το MVp
            if y > 0:
                upper_block_MV = np.array([MV_y_FS_RDO[y - 1, x], MV_x_FS_RDO[y - 1, x]])
            else:
                upper_block_MV = np.array([0, 0])
            
            if x > 0:
                left_block_MV = np.array([MV_y_FS_RDO[y, x - 1], MV_x_FS_RDO[y, x - 1]])
            else:
                left_block_MV = np.array([0, 0])
            
            if y > 0 and x < num_blocks_x - 1 :
                upper_right_block_MV = np.array([MV_y_FS_RDO[y - 1, x + 1], MV_x_FS_RDO[y - 1, x + 1]])
            else:
                upper_right_block_MV = np.array([0, 0]) 


            
            MVp = np.round(np.median([upper_right_block_MV, upper_block_MV, left_block_MV], axis=0)).astype(np.int32)
            

            


            


    # Εξέταση όλων των πιθανών μετατοπίσεων του block του οποιου εξεταζουμε
            for dy in range(-search_range, search_range + 1):


                MVD[0] = dy - MVp[0]
                
                if MVD[0] > 0 :
                    k = 2 * MVD[0] - 1
                else :
                    k = -2 * MVD[0]
                
                L_y = 2 * math.floor(math.log2(k + 1)) + 1
                

                for dx in range(-search_range, search_range + 1):

                    # Yπολογιζω τις πραγματικες συντεταγμενες 
                    previous_frame_block_coordinates_x = x * B + dx
                    previous_frame_block_coordinates_y = y * B + dy
                    if (previous_frame_block_coordinates_y < 0 or previous_frame_block_coordinates_x < 0 or
                        previous_frame_block_coordinates_y + B > H or previous_frame_block_coordinates_x + B > W):
                        continue

                    # Υπολογιζω το block με το οποιο θα συγκρινω
                    previous_block = previous_frame[previous_frame_block_coordinates_y:previous_frame_block_coordinates_y + B,
                    previous_frame_block_coordinates_x : previous_frame_block_coordinates_x + B]

                    # Υπολογισμός SAD
                    sad = np.sum(np.abs(original_block.astype(np.int32) - previous_block.astype(np.int32)))
                    sad_count += 1

                    #Συγκριση SAD
                    if sad < best_sad:
                        best_sad = sad
                        best_sad_position[0] = dy
                        best_sad_position[1] = dx


                    # Υπολογισμος RDO , J = SAD + λ·R(MVD)
                    
                    MVD[1] = dx - MVp[1]
                    
                    if MVD[1] > 0 :
                        k = 2 * MVD[1] - 1
                    else :
                        k = -2 * MVD[1]
                    
                    L_x = 2 * math.floor(math.log2(k + 1)) + 1
                    
                    
                    RDO = L_x + L_y
                    
                    j = sad + lam * RDO
                    
                    
                    
                    if best_j > j:
                        best_j = j
                        best_j_position[0] = dy
                        best_j_position[1] = dx




                    


            # Αποθηκευω το Motion Vector για καθε block
            MV_x_FS_SAD[y, x] =  best_sad_position[1]
            MV_y_FS_SAD[y, x] = best_sad_position[0]
            dx = MV_x_FS_SAD[y,x]
            dy = MV_y_FS_SAD[y,x]


            # Aντιστάθμιση κίνησης
            predicted_frame_RDO[y * B:y * B + B, x * B:x * B + B] = previous_frame[y * B + dy : y * B + dy + B, x * B + dx : x * B + dx + B]

            MV_x_FS_RDO[y, x] = best_j_position[1]
            MV_y_FS_RDO[y, x] = best_j_position[0]
            dx = MV_x_FS_RDO[y, x]
            dy = MV_y_FS_RDO[y, x]
                
                


   


    if loop_counter < 5 :
        print("Full Search\n\n\n")
        


                

    # Three Step Search


    # Blocks για υπολογισμο του RDO
    upper_block_MV = np.zeros((2), dtype=np.int32)
    left_block_MV = np.zeros((2), dtype=np.int32)
    upper_right_block_MV = np.zeros((2), dtype=np.int32)
    MVD = np.zeros((2), dtype=np.int32)


    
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

    # Επανάληψη σε όλα τα blocks του current frame
    for y in range(num_blocks_y):
        for x in range(num_blocks_x):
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
            
            # Aντιστάθμιση κίνησης
            predicted_frame_RDO[y * B:y * B + B, x * B:x * B + B] = previous_frame[y * B + dy : y * B + dy + B, x * B + dx : x * B + dx + B]
            

    if loop_counter < 5:
        print("Three Step Search\n\n\n")
   













