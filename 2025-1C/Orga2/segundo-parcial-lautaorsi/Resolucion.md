### Definir el array que llevará registro de las reservas y liberaciones de memoria

Asumo que tenemos el array guardado en la variable global array_memoria junto a otra variable indice como para ir iterando sobre el array (el indice va a marcar el ultimo elemento en uso del indice), este array va a contener punteros a structs con el siguiente formato

    typedef struct memoria {
        vaddr_t direccion                   <--- marcara la direccion virtual de la pagina reservada
        uint16_t id_tarea                   <-- retorna el indice de la tarea dentro de sched_tasks
        uint8_t usada = 0                   <--- 0 si no esta en uso ni fue llamada, 1 si esta en uso, 2 si esta esperando ser liberada        
    } memoria

Por otro lado, modifico el sched_entry_t definido en el tp 

    typedef struct {
        int16_t selector
        task_state_t state
        int32_t cantidad_paginas = 0        <-- Marca la cantidad de paginas pedida por la tarea
        vaddr_t prox_dir = 0xA10C0000       <-- Marca la proxima direccion a retornar por el malloco
    } sched_entry_t;

### Implementar la syscall malloco y el mecanismo completo de lazy allocation

Definimos una idt entry de la forma IDTENTRY3(99) para la interrupcion malloco ya que tiene que ser accesible por el usuario, asumo ademas que el valor en bytes será pasado mediante el registro edi

    _isr99:
        pushad

        push edi

        call malloco

        popad
        iret

que llamara a malloco en C, este va a encargarse del "front end" de pedir el nuevo espacio, sin realmente pedir la nueva memoria, retorna la direccion virtual 

    void* malloco(size_t size){
        
        uint16_t cantidad_paginas_pedidas = size / 4096;                        ;dividimos el tamaño por 4kb para ver la cantidad de paginas a reservar lazy

        sched_entry_t* tarea_sched = sched_tasks[current_task]                  ;pido el struct de la tarea 

        if(tarea_sched.cantidad_paginas + cantidad_paginas_pedidas > 1024){
            return 0x00000000                                                   ;handleo pedir mas de 4mb (1024 kb) 
        }

        for(int i = 0; i < cant_paginas; i++){
            indice =+ 1;                                                        ;actualizo indice de array                                                  
            memoria* memoria_a_pedir = array_memoria[indice];                   ;Obtenemos el puntero al struct de la nueva posicion del array
            memoria_a_pedir.id_tarea = current_task;                            ;asignamos id de la tarea que pidio la memoria (id de la tarea actual)
            memoria_a_pedir.usada = 1;                                          ;marcamos que la memoria esta en uso
            memoria_a_pedir.direccion = tarea_sched.prox_dir                    ;asignamos la direccion contigua valida
            tarea_sched.prox_dir = tarea_sched.prox_dir + 0x1000                ;actualizamos la direccion contigua valida a la proxima 
        }

        return memoria_a_pedir.direccion                                        ;retornamos la direccion virtual malloco-eada
    }


Logicamente debemos modificar la rutina del page fault tal que ahora incorpore estos nuevos comportamientos, pues cuando el procesador intente acceder a la direccion virtual se va a encontrar con que no está la correspondiente pagina presente

    _isr14:
        
        pushad
        
        call handle_rutina                  ;asumo que la direccion a la que se quiso acceder se pasa mediante el registro edi

        cmp eax, 1                          ;si retornó 1 es porque se handleo la rutina, el usuario ahora va a tener efecivamente la memoria
        je .fin
                     
        jmp eax:0                           ;si no es igual a 1, retornó un tss_selector y debemos hacer el jump far

        .fin:
	    popad
	    add esp, 4 ; error code
	    iret    




Que llamara a handle_rutina en C, aca si realmente pedimos la nueva pagina y la asignamos a la direccion virtual

    uint16_t handle_rutina(uint32_t edi){

        vaddr_t direccion_virtual = (vaddr_t*) edi;                     ;casteamos a direccion virtual el parametro pasado x edi

        sched_entry_t* tarea_sched = sched_tasks[current_task];         ;buscamos el struct sched_entry_t de la tarea en ejecucion


        for(int i = 0; i < indice; i++){                                                                    ;iteramos sobre el array de memoria
            memoria* mem = array_memoria[i];
            if(mem.id == current_task && mem.direccion == direccion_virtual){                               ;verificamos q sea una direccion pedida por la tarea
                
                paddr_t* nueva_pagina = mmu_next_free_user_page();                                          ;pedimos una nueva pagina del area de usuario

                zero_page(nueva_pagina)                                                                     ;limpiamos la nueva pagina para que tenga todo 0

                mmu_map_page(rcr3(), direccion_virtual, nueva_pagina, MMU_P|MMU_W|MMU_U);                   ;mapeamos la direcc virtual con la fisica

                mem.usada = 1;                                                                              ;marcamos que esta en uso

                return 1                                                                                    ;retornamos 1 pues era un acceso valido del malloco
            }
        }

        sched_disable_task(current_task)                                                                        ;sacamos la tarea del scheduler
        
        for(int i = 0; i < tarea_sched.cantidad_paginas; i++){
            uint32_t posible_puntero = 0xA10C0000 + (i * 4096);                                                 ;hago el calculo para apuntar a la direcc sumando  
                                                                                                                ;los bytes correspondientes de offset a la base
            
            chau(posible_puntero)                                                                                      
        }                                                                                   ;borro entonces todos los posibles punteros que pidio la tarea

        uint16_t selector = sched_next_task()                                                                   ;buscamos selector de siguiente tarea

        return current_task                                                                                     ;retornamos selector
    }


### Implementar la syscall chau y la tarea especial de nivel 0

Definimos una idt entry de la forma IDTENTRY3(98) para la interrupcion chau ya que tiene que ser accesible por el usuario, asumo ademas que la direccion será pasada mediante el registro edi

    _isr98:
        pushad
        
        push edi            ;pusheo en la pila el valor de edi para la funcion chau en C
        call chau

        popad
        iret

Luego defino el comportamiento de void chau(void* ptr) de la siguiente forma

    void chau(void* ptr){
        
        vaddr_t* direccion_virtual = (vaddr_t*) ptr;

        for(int i = 0; i < indice; i++){                                                                        ;iteramos sobre el array de memoria
            if(array_memoria[i].id == current_task && array_memoria[i].direccion == direccion_virtual){         ;buscamos el indice
                array_memoria.usada = 2;                                                                        ;marcamos que quiere ser liberada
            }
        }
    }

Por ultimo tenemos que modificar la interrupcion de clock para que llame al limpiador, podemos agregar una variable contador_clocks que cuente los ciclos actuales para saber si efectivamente debemos limpiar o no

    _isr32:
        pushad
        
        call pic_finish1
        call limpiador
        
        ...

        popad
        iret
        
La funcion limpiador no necesita parametros, simplemente verificara si pasaron 100 ciclos de clock, en ese caso lo que haremos sera lo siguiente
1. Recorremos el array buscando las posiciones que tengan el atributo uso en 2 (esperando a ser liberadas)
2. Buscamos la tss de la tarea
3. Obtenemos el registro CR3 de la tarea
4. Usando el CR3 y el atributo direccion (que nos da la direccion virtual) podemos llamar a mmu_unmap_page(uint32_t cr3, vaddr_t virt)

    void limpiador(){
        if(ciclos_clock == 100){

            for(int i = 0; i < indice; i++){
                if(array_memoria[i].uso == 2){                              ;si esta esperando a ser liberada, la libero
                    uint8_t id_tarea = array_memoria[i].id;                 ;obtengo el id de tarea
                    sched_entry_t sched_tarea = sched_tasks[id_tarea];
                    int16_t selector_tarea = sched_tarea.selector;
                    tss_descriptor_t* descriptor = gdt[selector_tarea * 8];
                    tss_t* tss_tarea = descriptor.base31_24 | (descriptor.base23_16 >> 23) | (descriptor.base15_0 >> 15); 
                    uint32_t cr3 = tss_tarea.cr3;
                    mmu_unmap_page(cr3, array_memoria[i].direccion)         ;liberamos la memoria
                }
            }
            ciclos_clock = 0;
        }
        ciclos_clock++;
    }



