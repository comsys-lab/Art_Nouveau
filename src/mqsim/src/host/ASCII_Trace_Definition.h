#ifndef ASCII_TRACE_DEFINITION_H
#define ASCII_TRACE_DEFINITION_H

enum class Trace_Time_Unit { PICOSECOND, NANOSECOND, MICROSECOND};//The unit of arrival times in the input file
#define PicoSecondCoeff  1000000000000	//the coefficient to convert picoseconds to second
#define NanoSecondCoeff  1000000000	//the coefficient to convert nanoseconds to second
#define MicroSecondCoeff  1000000	//the coefficient to convert microseconds to second
#define ASCIITraceTimeColumn 0
#define ASCIITraceDeviceColumn 1
#define ASCIITraceAddressColumn 2
#define ASCIITraceSizeColumn 3
#define ASCIITraceTypeColumn 4
#define ASCIITraceWriteCode "0"
#define ASCIITraceReadCode "1"
#define ASCIITraceWriteCodeInteger 0
#define ASCIITraceReadCodeInteger 1
#define ASCIILineDelimiter ' '
#define ASCIIItemsPerLine 5
#define ASCIIMaxItemsPerLine 7 //Atnv: optional 6th column = flags, optional 7th column = operator that needs the request
#define ASCIITraceFlagsColumn 5
#define ASCIITraceTrimCode "2"
#define ASCIITraceReserveCode "3"
#define ASCIITraceOpCode "4" //Atnv: operator marker (closed-loop operator-synchronized replay)
#define ASCIITraceNeedColumn 6
#define ASCII_LINE_SIZE_OK(n) ((n) >= ASCIIItemsPerLine && (n) <= ASCIIMaxItemsPerLine)

#endif // !ASCII_TRACE_DEFINITION_H
