# Parte 1

#### 1. Explorando el manual Intel Volumen 3: System Programming. Sección 2.2 Modes of Operation. ¿A qué nos referimos con modo real y con modo protegido en un procesador Intel? ¿Qué particularidades tiene cada modo?

El modo real trabaja con el entorno correspondiente al modelo de procesador actual, con retrocompatibilidad respecot al software ya existente y la arquitectura moderna, mientras que el modo protegido trabaja con el entorno de un procesador Intel 8086 y un par de extensiones extra.

#### 2. Comenten en su equipo, ¿Por qué debemos hacer el pasaje de modo real a modo protegido? ¿No podríamos simplemente tener un sistema operativo en modo real? ¿Qué desventajas tendría?

Hacer el pasaje a modo protegido nos permite "formatear" y modificar los compartamientos mas crudos del comportamiento de la maquina.  
Las desventajas de utilizar el modo real es que tiene medidas para automatizar el power-up y reset, así como protecciones de los procesos que nos impedirían crear nuestro propio kernel
