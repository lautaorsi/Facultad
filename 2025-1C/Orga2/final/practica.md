1. Ejecución Fuera de Orden. Concepto y funcionamiento generales. Ventajas respecto de un approach superescalar en orden. Considerar para la comparación que ambos modelos tienen la misma cantidad de vías de ejecución.

El concepto de la ejecucion fuera de orden es procesar instrucciones en un orden distinto al esperado por el programa, para esto es fundamental primero decodificar la instruccion ya que necesitamos poder verificar las dependencias entre registros. Las ventajas que tiene es que reduce la cantidad de hardware empleado (vs el superescalar), tenemos menos riesgos de accesos a memoria simultaneos y -si es aplicado un algoritmo correcto- no tendremos tantos problemas respecto a WAR, RAW y WAW. Dicho esto, es importante notar que deberemos emplear algun tipo de algoritmo que nos permita evitar problemas entre dependencias, romper el orden logico y las excepciones imprecisas.

2. Explicar el algoritmo de Tomasulo. ¿Cuáles son los riesgos que resuelve? Explicar cuales son los bloques de hardware que se agregan a un procesador superescalar y como funciona cada uno.

El algoritmo de Tomasulo permite renombrar registros asignandoles "valores temporales" o estados segun las instrucciones que los usan y pisan, usar OOOE sin este algoritmo nos presenta riesgos como WAR (Write, After Read), RAW (Read, after write), WAW (write, after write). Utilizaremos para esto la Register Alias Table que mantendra siempre el ultimo tag asignado a cualquier registro dado, con su valor y validez, por otro lado una (o mas) reservation station(s) que iran recibiendo instrucciones ya decodificadas para despachar a las unidades funcionales correspondientes una vez esten listos sus operandos, aqui es donde se genera un vinculo entre productor/consumidor pues el indice dentro de la RS es el que sera asignado como tag para el operando destino en la RAT. Cuando estas unidades terminan de procesar la instruccion y generan un resultado este es broadcasteado por el Common Data Bus (CBD) con el formato tag-valor, tanto la RAT como la(s) RS estaran observando el Bus para almacenar cualquier tag que contengan en sus valores 



3. Predictor de saltos de 2 bits. Motivación y funcionamiento. ¿Qué limitación resuelve respecto del Predictor de 1 bit?

El predictor de saltos de 2 bits es en relacion complejidad-hitRate el mejor para su funcion, tenemos el siguiente esquema:
- Taken Strong: Si acertamos nos quedamos aca, si erramos pasamos a Taken Weak
- Taken Weak: Si acertamos pasamos a Taken Strong, si erramos pasamos a Non-Taken Weak
- Non-Taken Weak: Si acertamos pasamos a Non-Taken Strong, si erramos pasamos a Taken Weak
- Non-Taken Strong: Si acertamos nos quedamos aca, si erramos pasamos a Non-Taken Weak

En lineas generales lo que nos permite esto es no cambiar nuestra prediccion si erramos un salto, esto en 1 bit podia generar que si por ejemplo un loop siempre tira taken, cambia a non taken y luego retoma taken vamos a tener 2 fallos.

4. Explicar las diferentes políticas de escritura de un sistema de memoria compuesto por un cache de datos de L1 y un subsistema de Memoria Dinámica, y su relación con la coherencia entre ambos datos.

Tenemos 2 opciones de escritura:
- Write through: En este sistema siempre que se quiera escribir un dato vamos a tener que replicar la informacion en todos los niveles inferiores, esto nos asegura la coherencia a lo largo de nuestro sistema pero es altamente costoso ya que si tenemos por ejemplo 5 escituras seguidas vamos a actualizar 5 veces toda la jerarquia.
- Write back: Esta es una especie de Write Through Lazy, ya que si bien vamos a escribir eventualmente los datos en el resto de la jerarquia, lo haremos unicamente cuando sea indispensable (en este caso cuando la linea que esta modificada vaya a ser desalojada para ingresar nueva data a la cache), esto nos permite escribir multiples veces sobre un dato sin tener que replicarlo en toda la jerarquia. Si bien suena fantastico tenemos un gran problema respecto a la coherencia en sistemas SMP, dado que actualizar valores en la cache local de cada core implica memoria incoherente/sucia que no debe ser accedida por otros cores. 

5. ¿Cuál es mas apto para un sistema Monoprocesador y cuál para un sistema SMP? Justificar

A fin de cuentas es una decision propia en relacion a optimizacion-complejidad, usar un sistema Write Back es ampliamente mejor en ambos casos pero implica un incremento en la complejidad del sistema en el modelo SMP (no asi para monoprocesadores ya que ellos son los unicos que trabjaran el dato y utilizarn para esto siempre el ultimo dato modificado, ya sea cache o memoria). Si bien es complicado, asegura un menor uso del bus de sistema y procesador.

6. ¿Qué entiende por snooping y con qué elementos circuitales se implementa? ¿Cómo se complementa con el protocolo MESI?

El snooping es el concepto de tener en todos los controladores caches de cada core un pseudo-bus que espiara el bus de sistema observando los accesos a memoria de los otros cores, esto se consigue teniendo lineas que permitan obtener los bits de control (read/write) y la direccion que pretende ser accedida. <br>
Se complementa con MESI ya que esto es utilizado para casos como lecturas de lineas presentes en otros caches y escrituras, para esto necesitaremos ademas lineas para RFO, que servira para escribir lineas cuando estas estan en estado Shared o Invalid, y Shared, que servira para dar aviso a cualquier core que pretenda leer el dato que no sera el unico en posesion del mismo.

7. Explicar cómo se maneja el protocolo MESI cuando una línea en el controlador 2 está en estado M y el core 1 inicia un ciclo de lectura a esa dirección.

Lo que ocurrira es que el controlador de cache 2 espiara el bus de sistema, verá que se va a leer una linea que el tiene modificada y cortara el acceso, realizara el write back en memoria y se degradara a shared, luego podra realizar la lecutra el otro core, que recibira por la linea shared el aviso de compartido y se pondra en estado shared tambien, con el nuevo valor de la informacion.




Un sistema tiene un caché L1 de datos con las siguientes características:
Memoria cache de asociativo a línea (no sets) de 4 vías y 32 KiB de tamaño. Line Size = 32
bytes, Address Bus Size: 40 Bits.
Determinar los siguientes parámetros del Directorio Cache (Cada respuesta es una cantidad.
Se pide justificar cada respuesta):

a) Tag Size
15 bits

b) # Sets


c) Formato de una entrada del Directorio Cache.
15 bits mas significativos es el tag


d) #Total de Entradas del directorio cache
32 kib / 32 bytes

e) # Líneas por tag
1

Notas: 
32 kib en 4 vias -> 4 vias de 8 kib
El tamaño del tag se define por la cantidad de bits necesarios para abarcar la cantidad de paginas, sabemos que la memoria es de 32 kib y que el controlador ve las paginas del tamaño de sus vias, en este caso 8 kib, tenemos entonces 32 kib / 8 kib = 4 kib, esto se puede medir en 15 bits  
La cantidad de entradas es 32 kib / 32 bytes (cada linea es de 32 bytes y tenemos 32kib de info a dividir en lineas)

