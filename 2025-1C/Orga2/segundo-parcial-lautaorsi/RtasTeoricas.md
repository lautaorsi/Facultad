Se pide:
| # | Nro.Pag | Descriptor | Ctrl |
| ------ | ------ | ------ | ------ |
| 1 | 7C047 | 0EF00121 | ccc |
| 2 | 7EEF0 | 1EF01067 | ccc |
| 3 | EC004 | 001F0163 | ccc |
| 4 | EC005 | 001F7123 | ccc |
| 5 | 46104 | 1F011005 | ccc |
| 6 | 46109 | 1F010027 | ccc |

**CR3 = 0x000E4000**

a) Para las entradas 1 y 2 de la TLB, escribir el contenido de sus correspondientes descriptores en cada nivel de la jerarquía de tablas de traducción a direcciones físicas, considerando que se trata de las dos primeras páginas requeridas al ejecutar la tarea.

    Entrada 1:
    page_directory = 00000000000011101000----0-100001          
    page_table = 00000000000111110000---000100001
    Entrada 2: 
    page_directory = 00011111010000000000----0-100001
    page_table = 01111110110111110000---000100001

b) Especificar para cada PDE que valor deben tener los bits U/S y R/W para ser consistentes con el contenido de la TLB. Respuestas posibles en cada caso: 0, 1 o X (indistinto).



c) Suponiendo que las seis entradas están siendo utilizadas por una misma tarea y por cada task switch se modifica CR3. ¿Qué ocurre con cada una al momento del task switch? ¿Cual es el tratamiento para aquellas que se han modificado?

    Aquellas que fueron modificadas deberan ser eliminadas de la tabla para evitar inconsistencias y/o escrituras en lugares no deseados 

d) ¿Cuál es la función dentro de la TLB de los bits identificados genéricamente como Ctrl?



¿Por qué un sistema que utilice dos o más niveles de privilegio diferentes debe usar una TSS aún cuando la conmutación de tareas es manual?
