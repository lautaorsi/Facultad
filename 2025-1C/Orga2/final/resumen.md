
# Memoria

## Cache

### Line replacement

1. Random: Selecciona al azar la linea a ser desalojada y reemplazada por aquella que no encontro en el cache
2. Least Recently Used: Desaloja la que fue usada por ultima vez hace mas tiempo
3. First In First Out: Desaloja la ultima que fue accedida 

### Write policies
1. Write Through: Se escribe en la memoria cache y los niveles inferiores. <br>
   - Ventajas: Implementacion sencilla. Asegura coherencia.
   - Desventaja: Escritura lenta.
2. Write Back: Se escribe solo en la memoria cache, cuando vaya a ser desalojada recien ahi se escribe en los niveles inferiores. <br>
    - Ventajas: Se escribe a maxima velocidad. Poco consumo de energia.
    - Desventaja: No asegura coherencia. 
 <br> **Importante: notar que para esto necesitaremos marcar si una linea esta _Dirty_ o _clean_** 

### Write miss 
1. Write allocate: Se lee la linea cache y luego se escribe.
2. No-Write allocate: Se escribe en el nivel inferior inmediato, se subirá recien cuando se lea.

### Protocolos de coherencia

#### MESI: 

- (M)odified: Linea presente solamente en este cache y que fue modificada respecto a la memoria del sistema (Write Back).

- (E)xclusive: Linea presente solamente en este cache y que no fue modificada.

- (S)hared: Linea presente y **puede** estar presente en cache de otros procesadores.

- (I)nvalid: Linea invalida. <br>

Necesitaremos una forma de invalidar la linea en todos los otros caches, logrado con el protocolo snoopy que hace que todos los caches reciban actualizaciones y sigan una serie de acciones en base a esto. <br>


Lineamientos fundamentales de mesi: 
- pedidos de lectura se resuelven en cache, salvo que sea linea invalida
- cada linea invalida en el cache se busca en la jerarquia inferior inmediata
- lineas shared o exclusive pueden pasar a ser invalidas en cualquier momento
- modified tambien, pero requiere write back primero
- modified sobreescrita por su cpu se queda modified
- exclusive sobreescrita pasa a modified
- shared sobreescrita requiere lineas invalidas en todos los otros caches 


#### MESIF:

Entre todas las lineas compartidas por mas de un cache (en estado S) tiene que haber una con estado F.
Basicamente, la linea que tiene el F actua como forwarder para enviar el dato al cache que lo solicita, como es un estado impreciso y no se notifica puede ocurrir que no quede ninguna linea F pero si varias shared, en ese caso cuando haya un read miss va a tener que buscarlo en niveles inferiores.

#### MOESI:

Cuando hay un read miss en una linea que un cache tiene modified, en vez de hacer write back y degradarse a shared va a tomar el control de la linea como Ownership, pasando a encargarse de mantener la coherenciam, marcando como dirty la LLC/memoria y enviando el dato a la cache que produjo el read miss.

#### Extra
Agreagados de hardware para el protocolo MESI:
1. linea shared: usada para dar aviso de que el dato esta en la cache de otro core
2. linea RFO (read for ownership): usada cuando una linea en estado invalid o shared va a ser escrita, invalida la linea en todas las otras caches, hace que frene el fetch de memoria para permitir que el core que tiene esa linea modificada pueda escribirlo (terminando el write back) antes de que la otra lo lea.  


# Paralelismo de instrucciones 

## Pipeline y sus obstaculos

Obviamente el pipeline no puede funcionar de una forma "lineal", esto puede traer serios problemas a la hora de encontrarnos con obstaculos categorizados en:
- Obstaculos estructurales (dos operaciones requieren acceder a memoria al mismo tiempo, no se puede y debemos retrasar lo necesario una de las dos) <br> **Posible solucion: ensanchar buses, partir cache L1 en datos e instrucciones Desventaja: costoso**
- Obstaculos de datos (se requiere usar un dato en un orden distinto al logico del programa, tipo x = 2 + 3 ; z = 2 + x pero primero llegamos a la 2da operacion, tenemos un stall)<br>
 **Posible solucion: forwarding del resultado. Desventaja: solo funciona back-to-back** 
- Obstaculos de control (saltos condicionales que nos hacen perder todas las instrucciones que habiamos hecho de forma preventiva) <br>
**Posible solucion: predicciones de saltos**

En cualquier caso, estos obstaculos causan lo que llamamos **_pipeline stall_**, cosa que queremos evitar.

## Predicciones de saltos

Tenemos distintos tipos de predictores de saltos:
#### Compilador-dependientes
- Predict taken, asumimos que se va a tomar el salto siempre. **Es particularmente util para loops**
- Predict non-taken, asumimos que **no** se va a tomar el salto siempre. 
- Predict delayed, calculamos el resultado de tomar la branch y lo almacenamos, pero solo la aplicamos si efectivamente se toma el salto.

#### Hardware-dependientes (prediccion dinamica)

- Branch prediction buffer, una tabla que indica si se tomo o no el salto la ultima vez y predecimos que va a ocurrir eso mismo. 
   - 1 bit: 1 taken | 0 non-taken
   - 2 bit: 11 taken-strong | 10 taken-weak | 01 non-taken-weak | 00 non-taken-strong

- Branch Target Buffer, una tabla con la direccion de instruccion de salto y la direccion de la primera instruccion de la branch tomada por ultima vez. Si esta vacia se asume taken, va a ir cambiando segun que fue el ultimo salto tomado.

## Superescalar 
Incrementa las chances de tener pipeline stalls por obstaculos de estructura (hay que tener cuidado con los accesos simultaneos a memoria entre pipelines). <br>
Fallas en las predicciones de saltos son incluso mas graves porque tenemos que limpiar ambos pipelines. <br>
Basicamente es enchufar mas pipelines para intentar resolver las cosas a mayor velocidad


## Ejecucion fuera de orden

Podemos implementar la ejecución fuera de orden para intentar evitar los pipeline stalls, obviamente esto conlleva riesgos como:
- Write, After Read (WAR), realizamos una operacion adelantada que sobreescribe un dato que se va a usar antes por otra operacion, leyendo un dato incorrecto.
- Write, After Write (WAW), realizamos una escritura adelantada y luego es pisada por una instruccion anterior, anulando la ultima.
- Read, After Write (RAW), realizamos una lectura adelantada pero teniamos una escritura antes, usando un dato viejo. 

Todo esto es implementado mediante hardware, dado que usar el compilador podria resultar en mas saltos que complican la situación.

#### Excepciones imprecisas
Tener excepciones y flushear el pipeline puede traer graves problemas si no almacenamos los datos en el orden correspondiente, mas alla del orden de ejecucion
Esto es: los resultados deben aparecer en el mismo orden en el que están las instrucciones, a pesar que su ejecución haya seguido otro orden.



## Tomasulo
El algoritmo de Tomasulo busca principalmente: 
- Minimizar RAW.
- Solucionar WAR y WAW mediante _Register Renaming_. 

Implementa dos nuevas tablas a continuacion de la _Unidad de Decodificacion_:
- Register Alias Table (RAT), que implementa el link productor-consumidor.
- Reservation Station (RS), complementa el link de la RAT y realiza los pasos necesarios para Tomasulo.
- Common Data Bus (CBD), que une las unidades mencionadas para enviar cada resultado y el tag que reemplaza


#### RAT (Register Alias Table)
Del tamaño de la cantidad de registros que hay. Se divide en 3 partes, _Tag_, _Valor_, _Valido_. <br>
Cada vez que decodificamos una operacion tomamos de la RAT el _Valor_ si Valido = 1 o _Tag_ si Valido = 0. <br>
Al operando destino de cada instruccion decodificada se le pone **Valido = 0 y *Tag = Nro de registro de la RS*** en la que se almaceno la instruccion. <br>
Si aparece una nueva escritura y *Valido* ya esta en 0, se sobreescribe el *Tag* -> RAT siemrpe mantiene el ultimo *Tag* valido y elimina el riesgo de **WAW   **

#### RS (Reservation Station)
Se encarga de completar el Register Renaming y de implementar las otras funciones de tomasulo:
- Mantener las instrucciones en espera hasta que esten listas para ser ejecutadas.
- Indicar cuando los operandos de una instruccion estan _"Ready"_
- Disparar la instruccion ni bien sus operandos estan _"Ready"_

La Reservation Station va a contener opcode, tag, valor, valido (1 y 2) y Control (3). <br> Es particularmente util el RS si hay una cantidad mucho mayor de registros que los registros de la arquitectura. <br>
El indice dentro de la RS es lo que usara la operacion como _Tag_ en la RAT


#### Interseccion RAT y RS
1. Unidad de Decodificacion envia instruccion decodificada
2. Se almacena la instruccion en la RS
3. Se setea el operando destino D como invalido en la RAT y tag = nro de registro de la operacion en la RS. **Si la RAT ya tenia Valido = 0 se pisa el tag**, con esto nos aseguramos que si habia una operacion en la RS que lo iba a escribir no va a encontrar el tag
4. Cualquier instruccion nueva que use D como op fuente va a setearlo como invalido en su RS y poner de tag el declarado en 3
5. Cuando la instruccion tenga todos sus operandos ready es despachada a la unidad funcional apropiada, si estan todas busy se encola y espera 
6. Una vez terminada la operacion, se transmite el tag-valor del op dest por el CDB, tanto la RAT (solo si no cambio el tag) como los RS se actualizan si necesitan de ese tag-valor
7. Se compara el tag con los del RAT y Valido = 0, si coincide se escribe el valor y setea Valido = 1

#### Common Data Bus (CBD)
Es un bus de datos que envia el tag-valor cuando se termina de ejecutar una instruccion en la unidad de funcion, llega a la RAT, los RS, las unidades funcionales, etc. 

#### ROB (ReOrder Buffer)
Sirve para cuando utilizamos resolucion especulativa (intentar resolver la operacion sin tener todos los operandos) sin almacenarlo en el operando destino. <br>
El resultado permanecera en el buffer hasta que se haga el _commit_ (sea almacenado en el op dest)
**Implementacion:**
- Ejecucion: Si faltan operandos monitorea el Bus de datos hasta que estos esten disponibles. Ejecuta las operaciones cuyos operandos estan en la RS.
- Write Result: Escribe el resultado en el slot del ROB, si alguna RS espera el resultado tambien lo escribe ahi. 
- Commit: Fase final, resultado almacenado en opDest. Si es con prediccion incorrecta flushea la entrada del ROB y vuelve a empezar usando la direcc correcta.
Esto se complementa con Tomasulo para evitar excepciones imprecisas



